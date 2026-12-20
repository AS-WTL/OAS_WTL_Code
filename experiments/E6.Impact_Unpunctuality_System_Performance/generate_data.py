"""创建或逐项验证两节共用的样本。重复运行不会覆盖已存在的不同样本。"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import truncnorm

from settings import (BASE_SEED, CASES, DATA, DIGITS, LOWER, N, P_NS, S,
                      SERVICE_MAX, SERVICE_MU, SERVICE_SD, UNIT, UPPER,
                      sample_spec, u_file)


def round_sig(x):
    fmt = f".{DIGITS}g"
    return np.array([float(format(v, fmt)) for v in x.ravel()]).reshape(x.shape)


def uniforms():
    # 复用原程序每个情景先抽 N 个 u，再抽 N 个服务时间的顺序。
    return np.random.RandomState(BASE_SEED).random_sample((S, 2, N))


def shared_sample():
    rng = random.Random(BASE_SEED)
    # 与旧代码一致，按患者再按情景抽取出诊指示变量。
    b = np.array([rng.random() >= P_NS for _ in range(S*N)], dtype=np.int8)
    b = np.ascontiguousarray(b.reshape(N, S).T)
    sd_log = np.sqrt(np.log(1 + (SERVICE_SD / SERVICE_MU)**2))
    mu_log = np.log(SERVICE_MU / UNIT) - sd_log**2 / 2
    upper_z = (np.log(SERVICE_MAX / UNIT) - mu_log) / sd_log
    z = truncnorm.ppf(uniforms()[:, 1], -np.inf, upper_z,
                      loc=mu_log, scale=sd_log)
    return round_sig(np.exp(z) * b), b


def arrivals(case, b):
    mu, sd = case
    u = truncnorm.ppf(uniforms()[:, 0], (LOWER-mu)/sd, (UPPER-mu)/sd,
                      loc=mu/UNIT, scale=sd/UNIT)
    # 爽约患者在最晚容许到达时间出现，服务时长为零。
    return round_sig(np.where(b, u, UPPER/UNIT))


def generate(folder=DATA):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ksi, b = shared_sample()
    files = {"ksi.npy": ksi, "b.npy": b}
    for case in CASES:
        files[u_file(case)] = arrivals(case, b)
    manifest = folder / "data_config.json"
    if any(folder.iterdir()):
        if not manifest.exists() or json.loads(manifest.read_text("utf-8"))["spec"] != sample_spec():
            raise ValueError(f"{folder} 中的配置不匹配。请在空目录生成新数据。")
        digest = json.loads(manifest.read_text("utf-8"))["sha256"]
        for name, array in files.items():
            path = folder / name
            if (not path.is_file() or not np.array_equal(np.load(path, allow_pickle=False), array)
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest[name]):
                raise ValueError(f"数据不一致，已保留原文件 {path}")
        print(f"已核验 9 个算例、{len(files)} 个数组，所有样本一致。")
        return
    for name, arr in files.items():
        np.save(folder / name, arr, allow_pickle=False)
    meta = {"spec": sample_spec(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sha256": {f: hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in files}}
    manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"共用数据已保存到 {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DATA)
    generate(parser.parse_args().output_dir)
