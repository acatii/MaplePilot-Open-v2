r"""游戏底层物理公式验证器（纯数学，不依赖游戏）。

用途
----
输入面板移速/跳跃力（百分比），输出对应的像素速度、加速度、
刹车距离、跳跃高度、滞空时间。用于验证 TRAE 写的运动控制器
是否会在角色"加速"之后算错。

用法::

    .venv\Scripts\python.exe tools/physics_calc.py                     # 默认表
    .venv\Scripts\python.exe tools/physics_calc.py --speed 130 --jump 110
    .venv\Scripts\python.exe tools/physics_calc.py --speed 103 --simulate

数据来源
--------
全部常量来自 `Reference-Client/Data/Map/Physics.img`（官方引擎参数）。
面板上限来自 `Reference-Client/config.ini`：
    speedMovementCap=140   移速上限 140%
    jumpCap=123            跳跃上限 123%
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

# ── 官方常量（Physics.img 原文） ────────────────────────────────
WALK_FORCE = 140000.0
WALK_SPEED = 125.0
WALK_DRAG = 80000.0
SLIP_FORCE = 60000.0
SLIP_SPEED = 120.0
GRAVITY_ACC = 2000.0
FALL_SPEED = 670.0
JUMP_SPEED = 555.0
MAX_FRICTION = 2.0
MIN_FRICTION = 0.05
SWIM_FORCE = 120000.0
SWIM_SPEED = 140.0
FLY_FORCE = 120000.0
FLY_SPEED = 200.0
FLOAT_DRAG1 = 100000.0
FLOAT_DRAG2 = 10000.0
FLOAT_COEFFICIENT = 0.01
SWIM_SPEED_DEC = 0.9
FLY_JUMP_DEC = 0.35

# ── 面板上限（config.ini 原文） ────────────────────────────────
SPEED_CAP = 140
JUMP_CAP = 123

#: 角色质量假设。官方不给质量，这是我们必须选的一个标定点。
#: 详见 docs/PHYSICS_FORMULA_REPORT.md 的「质量之谜」一节。
DEFAULT_MASS = 100.0


@dataclass(frozen=True)
class Motion:
    """某个面板数值下的运动学量。"""

    speed_percent: float
    jump_percent: float
    mass: float

    # ── 水平 ──
    @property
    def max_speed(self) -> float:
        """满速（px/s）= walkSpeed x 面板% / 100。"""
        return WALK_SPEED * self.speed_percent / 100.0

    @property
    def push_accel(self) -> float:
        """推力加速度（px/s^2）= walkForce / mass。"""
        return WALK_FORCE / self.mass

    @property
    def drag_accel(self) -> float:
        """阻力加速度（px/s^2）= walkDrag / mass。"""
        return WALK_DRAG / self.mass

    @property
    def time_to_max(self) -> float:
        """从静止到满速的时间（秒）。"""
        return self.max_speed / self.push_accel

    @property
    def distance_to_max(self) -> float:
        """从静止到满速走过的距离（px）。"""
        return self.max_speed ** 2 / (2.0 * self.push_accel)

    @property
    def brake_time(self) -> float:
        """从满速刹停的时间（秒）。"""
        return self.max_speed / self.drag_accel

    @property
    def brake_distance(self) -> float:
        """从满速刹停滑行的距离（px）。"""
        return self.max_speed ** 2 / (2.0 * self.drag_accel)

    # ── 垂直 ──
    @property
    def jump_speed(self) -> float:
        """起跳初速度（px/s）= jumpSpeed x 面板% / 100。"""
        return JUMP_SPEED * self.jump_percent / 100.0

    @property
    def jump_height(self) -> float:
        """最大跳跃高度（px）= v^2 / (2g)。"""
        return self.jump_speed ** 2 / (2.0 * GRAVITY_ACC)

    @property
    def jump_air_time(self) -> float:
        """平地满跳滞空时间（秒）= 2v/g。"""
        return 2.0 * self.jump_speed / GRAVITY_ACC

    @property
    def max_fall_speed(self) -> float:
        """最大下落速度（px/s），由 fallSpeed 截断。"""
        return FALL_SPEED

    @property
    def fall_time_from_jump_apex(self) -> float:
        """从跳跃最高点落回原高度的时间（秒）。"""
        return self.jump_speed / GRAVITY_ACC


def table(mass: float = DEFAULT_MASS) -> None:
    """打印面板 100~140 的对照表。"""
    print(f"角色质量假设 = {mass:.1f}")
    print(f"推力加速度 = {WALK_FORCE / mass:.1f} px/s^2", end="")
    print(f"   阻力加速度 = {WALK_DRAG / mass:.1f} px/s^2")
    print()
    header = (
        f"{'移速%':>6} {'满速px/s':>10} {'到满速s':>9} {'加速距离':>9}"
        f" {'刹车s':>7} {'刹车px':>8}"
    )
    print(header)
    print("-" * len(header))
    for pct in (100, 103, 110, 120, 130, 140):
        m = Motion(speed_percent=pct, jump_percent=100, mass=mass)
        print(
            f"{pct:>6} {m.max_speed:>10.2f} {m.time_to_max:>9.4f}"
            f" {m.distance_to_max:>9.2f} {m.brake_time:>7.4f} {m.brake_distance:>8.2f}"
        )
    print()
    header2 = (
        f"{'跳跃%':>6} {'起跳px/s':>10} {'跳高px':>9} {'滞空s':>8}"
    )
    print(header2)
    print("-" * len(header2))
    for pct in (100, 103, 110, 115, 120, 123):
        m = Motion(speed_percent=100, jump_percent=pct, mass=mass)
        print(
            f"{pct:>6} {m.jump_speed:>10.2f} {m.jump_height:>9.2f}"
            f" {m.jump_air_time:>8.4f}"
        )


def simulate(speed_percent: float, mass: float, dt: float = 1 / 60) -> None:
    """模拟按住方向键后松开，打印逐帧速度与位移。"""
    m = Motion(speed_percent=speed_percent, jump_percent=100, mass=mass)
    cap = m.max_speed
    vx = 0.0
    x = 0.0
    print(f"移速 {speed_percent}%  满速 {cap:.2f} px/s  dt={dt*1000:.2f}ms")
    print(f"{'帧':>4} {'t(ms)':>7} {'vx':>9} {'x':>9} {'阶段':>6}")
    for i in range(1, 41):
        if i <= 20:
            vx = min(cap, vx + m.push_accel * dt)
            phase = "按"
        else:
            vx = max(0.0, vx - m.drag_accel * dt)
            phase = "松"
        x += vx * dt
        if i <= 8 or 19 <= i <= 28:
            print(f"{i:>4} {i*dt*1000:>7.1f} {vx:>9.2f} {x:>9.2f} {phase:>6}")
        if i > 20 and vx <= 0:
            print(f"  -> 停止于第 {i} 帧，共 {x:.2f} px")
            break


def main() -> int:
    ap = argparse.ArgumentParser(description="游戏物理公式验证器")
    ap.add_argument("--speed", type=float, default=None, help="面板移速（百分比）")
    ap.add_argument("--jump", type=float, default=None, help="面板跳跃（百分比）")
    ap.add_argument("--mass", type=float, default=DEFAULT_MASS, help="角色质量假设")
    ap.add_argument("--simulate", action="store_true", help="逐帧模拟")
    args = ap.parse_args()

    if args.speed is None and args.jump is None:
        table(args.mass)
        return 0

    m = Motion(
        speed_percent=args.speed if args.speed is not None else 100,
        jump_percent=args.jump if args.jump is not None else 100,
        mass=args.mass,
    )
    print(f"面板移速 {m.speed_percent:.0f}%  面板跳跃 {m.jump_percent:.0f}%")
    print(f"  满速        = {m.max_speed:.2f} px/s")
    print(f"  推力加速度  = {m.push_accel:.2f} px/s^2")
    print(f"  阻力加速度  = {m.drag_accel:.2f} px/s^2")
    print(f"  到满速      = {m.time_to_max*1000:.1f} ms / {m.distance_to_max:.2f} px")
    print(f"  刹车        = {m.brake_time*1000:.1f} ms / {m.brake_distance:.2f} px")
    print(f"  起跳初速    = {m.jump_speed:.2f} px/s")
    print(f"  跳跃高度    = {m.jump_height:.2f} px")
    print(f"  滞空时间    = {m.jump_air_time*1000:.1f} ms")
    if args.simulate:
        print()
        simulate(m.speed_percent, args.mass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())