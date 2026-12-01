r"""复现报告 E-4/E-5：量化观测下的速度估计噪声 vs 物理积分精度。

用法：.venv\Scripts\python.exe -X utf8 scripts\verify_quantization_noise.py
"""
from __future__ import annotations

import statistics

STEP = 15.85    # 我们实测：world px per minimap px
V = 128.75      # v_max world px/s
DT = 0.016      # 控制周期
PUSH = 1500.0   # DEFAULT_PUSH_ACCEL
DRAG = 900.0    # DEFAULT_DRAG_ACCEL
VMAX = 125.0 * 103.0 / 100.0


def our_differencing(frames: int = 300) -> tuple[int, list[float]]:
    """我们的做法：对量化观测差分求速度。"""
    x_true = 0.0
    last_obs: float | None = None
    dt_acc = 0.0
    vels: list[float] = []
    for _ in range(frames):
        x_true += V * DT
        obs = round(x_true / STEP) * STEP
        if last_obs is not None:
            dt_acc += DT
            if obs != last_obs:
                vels.append((obs - last_obs) / dt_acc)
                dt_acc = 0.0
        last_obs = obs
    return len(vels), vels


def ai3_integration(frames: int = 300) -> list[float]:
    """AI3 做法：物理积分 + 稀疏校正，返回每帧位置误差。"""
    x = 0.0
    vx = 0.0
    x_true = 0.0
    errs: list[float] = []
    for _ in range(frames):
        dt = max(0.0, min(0.25, DT))
        if vx >= 0.0:
            vx = min(VMAX, vx + PUSH * dt)
        x += vx * dt
        x_true += V * DT
        obs = round(x_true / STEP) * STEP
        limit = max(1.0, STEP * 2.0)
        if abs(x - obs) > limit:
            x = obs
            vx = 0.0
        errs.append(x - x_true)
    return errs


def main() -> None:
    n, vels = our_differencing()
    print("=== 我们的做法：对量化观测差分 ===")
    print(f"量化步长 = {STEP} world px, 真实速度 = {V} px/s, 周期 = {DT * 1000:.0f}ms")
    print(f"真实每帧位移 = {V * DT:.3f} world px")
    print(f"量化步长 / 每帧位移 = {STEP / (V * DT):.1f} 倍")
    print(f"有效速度估计帧数: {n} / 300")
    print(f"min={min(vels):.1f} max={max(vels):.1f} "
          f"mean={statistics.mean(vels):.1f} stdev={statistics.stdev(vels):.1f}")
    print(f"相对误差 stdev/真实 = {statistics.stdev(vels) / V * 100:.1f}%")

    errs = ai3_integration()
    print()
    print("=== AI3 物理积分法 ===")
    print(f"位置误差 min={min(errs):+.2f} max={max(errs):+.2f} "
          f"mean={statistics.mean(errs):+.2f} stdev={statistics.stdev(errs):.2f} world px")
    print(f"折合小地图像素: max={max(abs(e) for e in errs) / STEP:.2f} px")


if __name__ == "__main__":
    main()
