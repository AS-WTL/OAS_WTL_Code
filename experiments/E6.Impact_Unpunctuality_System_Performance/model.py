"""读取同一份数据，按式 (4)–(11) 逐情景计算指标。"""
import hashlib
import json

import numpy as np

from settings import (ALPHA, BETA, CASES, DATA, DIGITS, FIELDS, GAMMA, LOWER, N,
                      S, SERVICE_MAX, SESSION, STEP, THETA, TICKS, UNIT, UPPER,
                      W_BAR, sample_spec, u_file)


def load_samples():
    path = DATA / "data_config.json"
    if not path.exists():
        from generate_data import generate
        generate()
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["spec"] != sample_spec():
        raise ValueError("参数与已有 data 不一致。请将旧数据和结果归档后重新生成。")

    def read(name):
        f = DATA / name
        if hashlib.sha256(f.read_bytes()).hexdigest() != meta["sha256"][name]:
            raise ValueError(f"样本校验失败 {f}")
        x = np.load(f, allow_pickle=False)
        if x.shape != (S, N) or not np.isfinite(x).all():
            raise ValueError(f"样本维度或数值错误 {f}")
        x.setflags(write=False)
        return x

    ksi, b = read("ksi.npy"), read("b.npy")
    if not np.isin(b, [0, 1]).all() or (ksi[b == 0] != 0).any():
        raise ValueError("请检查出诊指示变量及爽约者服务时间。")
    if np.any((ksi < 0) | (ksi > SERVICE_MAX/UNIT)):
        raise ValueError("服务时间超出范围。")
    low, high = (float(format(x/UNIT, f".{DIGITS}g")) for x in (LOWER, UPPER))
    result = {}
    for case in CASES:
        u = read(u_file(case))
        if np.any((u < low) | (u > high)) or np.any(u[b == 0] != high):
            raise ValueError(f"到达偏差或爽约者虚拟到达时间有误 {case}")
        result[case] = dict(u=u, ksi=ksi, b=b)
    return result


def check_schedule(minutes):
    if (len(minutes) != N-1 or any(type(x) is not int or x % STEP or
            not STEP <= x <= 7*STEP for x in minutes) or minutes[0] > min(minutes)):
        raise ValueError(f"排班须为 9 个间隔，每项是 6 至 42 分钟间的 6 的倍数，且首项最小。{minutes}")


def ticks(x):
    a = np.asarray(x)
    z = np.rint(a*TICKS).astype(np.int64)
    if np.any(z / TICKS != a):
        raise ValueError("样本超出当前整数精度，避免改变转诊边界，已停止。")
    return z


def evaluate(raw, minutes):
    """返回 6 个结果指标和 4 项成本。输入为 9 个分钟间隔，内部用整数判定等号。"""
    check_schedule(minutes)
    u, ksi, b = ticks(raw["u"]), ticks(raw["ksi"]), raw["b"]
    n_s, n = u.shape
    if n != N or b.shape != u.shape or ksi.shape != u.shape:
        raise ValueError("情景数组维度不匹配。")
    limit = W_BAR*TICKS//UNIT
    W = np.zeros_like(u)
    idle = np.zeros_like(u)
    diverted = np.zeros_like(u, dtype=bool)
    V = np.maximum(-u[:, 0], 0)
    idle[:, 0] = np.maximum(u[:, 0], 0)
    for k in range(1, n):
        gap = minutes[k-1]*TICKS//UNIT
        prev_service = ksi[:, k-1]*(~diverted[:, k-1])
        z = V + prev_service - gap + u[:, k-1] - u[:, k]
        V = np.maximum(z, 0)
        idle[:, k] = np.maximum(-z, 0)
        wait = np.maximum(V - np.maximum(-u[:, k], 0), 0)
        diverted[:, k] = wait >= limit
        wait = np.minimum(wait, limit)
        W[:, k] = wait
    end = u[:, -1] + V + ksi[:, -1]*(~diverted[:, -1])
    overtime = np.maximum(0, end + (sum(minutes)-SESSION)*TICKS//UNIT)
    # 与 E.4 一致。成本只对实际到诊者计等待和转诊，运营指标沿用全矩阵均值。
    parts = (ALPHA*int((W*b).sum())*UNIT/(TICKS*n_s),
             BETA*int(idle.sum())*UNIT/(TICKS*n_s),
             GAMMA*int(overtime.sum())*UNIT/(TICKS*n_s),
             THETA*int((diverted*b).sum())/n_s)
    cost = sum(parts)
    metrics = (cost/UNIT, cost, int(W.sum())*UNIT/(TICKS*n_s*n),
               int(idle.sum())*UNIT/(TICKS*n_s*n),
               int(overtime.sum())*UNIT/(TICKS*n_s), 100*int(diverted.sum())/(n_s*n))
    return metrics, parts


def make_row(case, raw, minutes):
    vals, _ = evaluate(raw, minutes)
    return dict(zip(FIELDS, (*case, json.dumps(minutes), *vals)))
