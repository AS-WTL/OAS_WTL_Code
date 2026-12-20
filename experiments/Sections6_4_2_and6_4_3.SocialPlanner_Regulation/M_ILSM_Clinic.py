# -*- coding: utf-8 -*-
"""Section 6.4.2 / 6.4.3 共用的诊所决策。直接运行本文件即可。"""
from e3_common import (
    CSV_PATH, DATA_DIR, S, N, unit, boundary_margins, load_data, save_schedule,
)

# 输入均为原始单位。theta 表示诊所承担的全部转移成本。
WBARS = (50, 60, 70, 80, 90)
THETAS = (20, 30, 40, 50, 60, 70, 80, 90)

# 与附录 E.3 一致，不设实际求解时限，要求求到最优。
TimeLimit = 1e100
MIPGap = 0.0
MIPGapAbs = 1e-10


def main():
    from e3_m_ilsm import run_instance

    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        from generate_data import generate_data
        generate_data(DATA_DIR, scenarios=S, patients=N)

    raw = load_data()
    total = len(WBARS) * len(THETAS)
    print(f"M-ILSM  S={S}  N={N}  共 {total} 个算例")
    print(f"结果追加至 {CSV_PATH}", flush=True)

    index = 0
    for W_minutes in WBARS:
        # 给定样本和 Wbar 后，边界裕量 eta 与 theta 无关。
        eta = boundary_margins(raw, W_minutes / unit)
        for theta_original in THETAS:
            index += 1
            print(f"\n[{index}/{total}] Wbar={W_minutes}, theta={theta_original}", flush=True)
            minutes = run_instance(raw, eta, W_minutes, theta_original,
                                   TimeLimit, MIPGap, MIPGapAbs)
            if minutes is None:
                raise RuntimeError(f"Wbar={W_minutes}, theta={theta_original} 未证明最优，未写入 CSV。")
            save_schedule(W_minutes, theta_original, minutes)

    print(f"本次运行已完成 {total} 组诊所最优排班。结果文件 {CSV_PATH}")


if __name__ == "__main__":
    main()
