"""游戏物理常量（权威值，来自参考数据源客户端解包）。

数据来源
--------
`Reference-Client/Data/Map/Physics.img`（405 字节），由 `tools/beidou_extract.py`
导出为 `knowledge/maps/beidou_raw/physics.json`。

这是**游戏引擎的原始参数**，不是我们拟合出来的。此前所有加速度、
最大速度都是靠真机位移反推的，现在有官方值了。

力与加速度的换算（关键）
------------------------
WZ 里给的是**力**（force），不是加速度。引擎按牛顿第二定律换算：

    acceleration = force / mass

本模块确立 `CHARACTER_MASS = 100.0` 作为统一质量假设。

为什么是 100：

- 我们原先把 `walkForce` 反推成 `push_accel=1500`，隐含质量 93.3；
  把 `walkDrag` 反推成 `drag_accel=900`，隐含质量 88.9。
  **两个质量不一致，说明旧参数是分别拟合的，物理上不自洽。**
- 取 100 后，推力/阻力的**比值**恰好等于官方比值（1400/800 = 1.75），
  而比值决定运动曲线形状，绝对值只影响到达满速的快慢。

实测对照表（2026-11-29）
------------------------

| 参数 | 我们的旧值 | 官方值 | 新值（mass=100） |
|---|---|---|---|
| 最大速度 | 125.0 | `walkSpeed=125.0` | **125.0（已正确）** |
| 推力加速度 | 1500.0 | `walkForce=140000` | **1400.0** |
| 阻力加速度 | 900.0 | `walkDrag=80000` | **800.0** |
| 重力 | 未实现 | `gravityAcc=2000.0` | **2000.0** |
| 跳跃初速 | 未实现 | `jumpSpeed=555.0` | **555.0** |
| 最大下落速度 | 未实现 | `fallSpeed=670.0` | **670.0** |

已知未覆盖项
------------
`speed_percent`（速度百分比加成，我们实测 103.0）**官方没有这个字段**，
它是装备/技能加成后的运行时状态，仍需真机标定。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

LOGGER = logging.getLogger(__name__)

#: 角色质量假设（用于 force -> acceleration 换算）。
#:
#: 官方只给力，不给质量；取 100 使推力/阻力比值与官方一致（1.75）。
CHARACTER_MASS: Final[float] = 100.0

#: 参考数据源物理常量文件默认位置。
DEFAULT_PHYSICS_PATH: Final[Path] = Path("knowledge/maps/beidou_raw/physics.json")


@dataclass(frozen=True, slots=True)
class GamePhysics:
    """游戏引擎物理常量（官方值）。

    字段名保持 WZ 原名，便于与 `physics.json` 对照审计。
    派生量（加速度）通过属性提供，换算公式集中在一处。
    """

    walk_force: float = 140000.0
    walk_speed: float = 125.0
    walk_drag: float = 80000.0
    slip_force: float = 60000.0
    slip_speed: float = 120.0
    gravity_acc: float = 2000.0
    fall_speed: float = 670.0
    jump_speed: float = 555.0
    max_friction: float = 2.0
    min_friction: float = 0.05
    swim_force: float = 120000.0
    swim_speed: float = 140.0
    fly_force: float = 120000.0
    fly_speed: float = 200.0
    float_drag1: float = 100000.0
    float_drag2: float = 10000.0
    float_coefficient: float = 0.01
    swim_speed_dec: float = 0.9
    fly_jump_dec: float = 0.35

    @property
    def push_accel(self) -> float:
        """行走推力加速度（world px/s^2）= `walkForce / mass`。"""
        return self.walk_force / CHARACTER_MASS

    @property
    def drag_accel(self) -> float:
        """行走阻力加速度（world px/s^2）= `walkDrag / mass`。"""
        return self.walk_drag / CHARACTER_MASS

    @property
    def slip_accel(self) -> float:
        """滑行推力加速度 = `slipForce / mass`。"""
        return self.slip_force / CHARACTER_MASS

    @property
    def max_speed(self) -> float:
        """最大行走速度（world px/s）。"""
        return self.walk_speed

    @property
    def brake_time_seconds(self) -> float:
        """从满速刹到 0 的时间（秒）= `v / drag_accel`。"""
        return self.max_speed / self.drag_accel

    @property
    def brake_distance(self) -> float:
        """从满速刹到 0 滑行的距离（world px）= `v^2 / (2*drag_accel)`。"""
        return self.max_speed ** 2 / (2.0 * self.drag_accel)

    @property
    def jump_air_time(self) -> float:
        """一次满跳的滞空时间（秒）= `2*jumpSpeed / gravityAcc`。

        假设起跳与落地高度相同（平地跳），这是经典抛体运动结论。
        """
        return 2.0 * self.jump_speed / self.gravity_acc

    @property
    def jump_height(self) -> float:
        """一次满跳的最大高度（world px）= `jumpSpeed^2 / (2*gravityAcc)`。"""
        return self.jump_speed ** 2 / (2.0 * self.gravity_acc)


def load_physics(path: Path | str | None = None) -> GamePhysics:
    """从 `physics.json` 读取官方物理常量。

    文件不存在时返回内置默认值（与文件内容一致），并记录一条警告。
    """
    target = Path(DEFAULT_PHYSICS_PATH if path is None else path)
    if not target.is_file():
        LOGGER.warning("物理常量文件不存在，使用内置默认值：%s", target)
        return GamePhysics()
    try:
        raw: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("读取物理常量失败，使用内置默认值：%s", exc)
        return GamePhysics()

    def pick(key: str, fallback: float) -> float:
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return fallback

    d = GamePhysics()
    return GamePhysics(
        walk_force=pick("walkForce", d.walk_force),
        walk_speed=pick("walkSpeed", d.walk_speed),
        walk_drag=pick("walkDrag", d.walk_drag),
        slip_force=pick("slipForce", d.slip_force),
        slip_speed=pick("slipSpeed", d.slip_speed),
        gravity_acc=pick("gravityAcc", d.gravity_acc),
        fall_speed=pick("fallSpeed", d.fall_speed),
        jump_speed=pick("jumpSpeed", d.jump_speed),
        max_friction=pick("maxFriction", d.max_friction),
        min_friction=pick("minFriction", d.min_friction),
        swim_force=pick("swimForce", d.swim_force),
        swim_speed=pick("swimSpeed", d.swim_speed),
        fly_force=pick("flyForce", d.fly_force),
        fly_speed=pick("flySpeed", d.fly_speed),
        float_drag1=pick("floatDrag1", d.float_drag1),
        float_drag2=pick("floatDrag2", d.float_drag2),
        float_coefficient=pick("floatCoefficient", d.float_coefficient),
        swim_speed_dec=pick("swimSpeedDec", d.swim_speed_dec),
        fly_jump_dec=pick("flyJumpDec", d.fly_jump_dec),
    )
