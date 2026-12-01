"""decision/strategy.py：最基础的跑图策略（阶段 4 第二部分）。

职责边界（严格按本轮任务）：
- 只做**跑图方向**决策：给当前位置和目标点，输出下一个该按的方向键。
- **不做打怪**：不产出攻击意图、不选目标、不看血蓝。那属于后续阶段。
- 不直接调用输入后端：只产出 Decision，由 loop 经 safety 执行。

方向判定按**水平优先**（2D 平台游戏的标准走法）：
    1. |dx| > horizontal_dead_zone（默认 15）-> 横走（right / left）
    2. 水平已对齐（|dx| 落在死区内）        -> 纵向（up / down，爬绳子/台阶）
    3. 纵向也完全对齐但还没到达            -> 用横走收掉剩余的 dx

**为什么不按 |dx| 与 |dy| 谁大选主轴**：旧实现是"绝对距离大的轴优先"，
目标在左上方时（dx=336, dy=428）会连按 5 次 up 然后被地形卡死——因为
纵向位移在平台游戏里必须依赖绳子/台阶，而横向位移在平地上永远可行。
横向对齐后再爬升，才是这类游戏的真实寻路逻辑。

到达判定用 dead zone（默认 1 个地图单位）：
进入死区就不再按键，避免在目标点附近来回抖动。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

from spatial.coordinate import Coordinate
from spatial.graph import PathPlan

LOGGER = logging.getLogger(__name__)

#: 方向键名（与 input 后端的按键白名单一致）。
KEY_LEFT: Final[str] = "left"
KEY_RIGHT: Final[str] = "right"
KEY_UP: Final[str] = "up"
KEY_DOWN: Final[str] = "down"

DIRECTION_KEYS: Final[tuple[str, ...]] = (KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN)

#: 到达死区（地图单位）：距离 ≤ 该值即认为到达。
DEFAULT_ARRIVAL_DEAD_ZONE: Final[int] = 1

#: 水平对齐死区（地图单位）：|dx| 不超过该值就认为"水平已对齐"，可以爬绳子。
#: 取 15 是因为小地图定位噪声在 10 个地图单位量级，再小会把噪声当方向。
DEFAULT_HORIZONTAL_DEAD_ZONE: Final[int] = 15

#: 决策原因（写入循环日志，验收门要求日志含决策理由）。
REASON_ARRIVED: Final[str] = "已进入到达死区"
REASON_HORIZONTAL: Final[str] = "水平未对齐，优先横走"
REASON_VERTICAL: Final[str] = "水平已对齐，纵向爬升"


class StrategyError(RuntimeError):
    """策略入参非法。"""


@dataclass(frozen=True, slots=True)
class Decision:
    """一次跑图决策。

    key 为 None 表示"不按键"（已到达）。reason 必须非空，供循环日志使用。
    """

    key: str | None
    reason: str
    current: Coordinate
    target: Coordinate
    distance: float

    def __post_init__(self) -> None:
        if not self.current.is_map:
            raise StrategyError(f"current 必须是 map 坐标，实际：{self.current.system}")
        if not self.target.is_map:
            raise StrategyError(f"target 必须是 map 坐标，实际：{self.target.system}")
        if self.key is not None and self.key not in DIRECTION_KEYS:
            raise StrategyError(f"key 必须是方向键或 None，实际：{self.key!r}")
        if not self.reason:
            raise StrategyError("reason 不能为空：循环日志必须记录决策理由")

    @property
    def arrived(self) -> bool:
        """本次决策是否表示已到达（无需按键）。"""
        return self.key is None

    def __str__(self) -> str:
        return (
            f"Decision(key={self.key!r}, reason={self.reason!r}, "
            f"current={self.current}, target={self.target}, distance={self.distance:.1f})"
        )


class RouteStrategy:
    """基础跑图策略：先横向对齐，再纵向爬升。"""

    def __init__(
        self,
        *,
        arrival_dead_zone: int = DEFAULT_ARRIVAL_DEAD_ZONE,
        horizontal_dead_zone: int = DEFAULT_HORIZONTAL_DEAD_ZONE,
    ) -> None:
        if not isinstance(arrival_dead_zone, int) or isinstance(arrival_dead_zone, bool):
            raise StrategyError(f"arrival_dead_zone 必须是整数，实际：{arrival_dead_zone!r}")
        if arrival_dead_zone < 0:
            raise StrategyError(f"arrival_dead_zone 不能为负：{arrival_dead_zone}")
        if not isinstance(horizontal_dead_zone, int) or isinstance(horizontal_dead_zone, bool):
            raise StrategyError(
                f"horizontal_dead_zone 必须是整数，实际：{horizontal_dead_zone!r}"
            )
        if horizontal_dead_zone < 0:
            raise StrategyError(f"horizontal_dead_zone 不能为负：{horizontal_dead_zone}")
        self._arrival_dead_zone = arrival_dead_zone
        self._horizontal_dead_zone = horizontal_dead_zone

    @property
    def arrival_dead_zone(self) -> int:
        """到达死区半径。"""
        return self._arrival_dead_zone

    @property
    def horizontal_dead_zone(self) -> int:
        """水平对齐死区：|dx| 在此范围内即认为水平已对齐。"""
        return self._horizontal_dead_zone

    def decide(self, current: Coordinate, target: Coordinate) -> Decision:
        """根据当前坐标与目标坐标，给出下一步方向。"""
        if not isinstance(current, Coordinate):
            raise StrategyError(f"current 必须是 Coordinate，实际：{type(current).__name__}")
        if not isinstance(target, Coordinate):
            raise StrategyError(f"target 必须是 Coordinate，实际：{type(target).__name__}")
        if not current.is_map or not target.is_map:
            raise StrategyError(
                f"策略只接受 map 坐标，实际：current={current.system}, target={target.system}"
            )

        distance = current.distance_to(target)
        if distance <= self._arrival_dead_zone:
            return Decision(
                key=None,
                reason=REASON_ARRIVED,
                current=current,
                target=target,
                distance=distance,
            )

        dx = target.x - current.x
        dy = target.y - current.y

        # 水平优先：只要还没横向对齐，就走平地（平地上横走永远可行，
        # 而纵向位移依赖绳子/台阶，盲目竖着走会被地形卡住）。
        if abs(dx) > self._horizontal_dead_zone:
            key = KEY_RIGHT if dx > 0 else KEY_LEFT
            reason = REASON_HORIZONTAL
            return Decision(
                key=key, reason=reason, current=current, target=target, distance=distance
            )

        # 水平已对齐：此时才爬绳子/走台阶。
        if dy != 0:
            # 地图的 y 轴与屏幕同向、向下为正（实测结论，见 spatial/minimap_map.py）：
            # 目标 y 更大 = 物理上更靠下 = 按 down。
            return Decision(
                key=KEY_DOWN if dy > 0 else KEY_UP,
                reason=REASON_VERTICAL,
                current=current,
                target=target,
                distance=distance,
            )

        # 纵向已完全对齐、横向在死区内但尚未到达（1 < |dx| <= 15）：
        # 继续用横走收掉剩余的 dx，否则会陷入"不按键但也没到达"的死循环。
        key = KEY_RIGHT if dx > 0 else KEY_LEFT
        return Decision(
            key=key,
            reason=REASON_HORIZONTAL,
            current=current,
            target=target,
            distance=distance,
        )

    def decide_toward_plan(self, current: Coordinate, plan: PathPlan) -> Decision:
        """朝路径规划的**下一个途经点**决策（不是直接朝终点）。

        直接朝终点会穿墙/跳层：例如从底层平台直奔上层平台，
        直线方向指向中间的空洞。必须逐点推进。
        """
        if not isinstance(plan, PathPlan):
            raise StrategyError(f"plan 必须是 PathPlan，实际：{type(plan).__name__}")
        next_point = self.next_waypoint(current, plan)
        return self.decide(current, next_point)

    def next_waypoint(self, current: Coordinate, plan: PathPlan) -> Coordinate:
        """返回路径中第一个"还没到达"的途经点。

        已到达的点会被跳过；若全部到达则返回最后一个点（终点）。
        """
        if not isinstance(current, Coordinate):
            raise StrategyError(f"current 必须是 Coordinate，实际：{type(current).__name__}")
        if not current.is_map:
            raise StrategyError(f"current 必须是 map 坐标，实际：{current.system}")
        if not plan.nodes:
            raise StrategyError("plan 不含任何节点")

        waypoints = plan.waypoints
        # 先定位角色在路径上的位置，再**向前**找：从序列开头扫描会在角色
        # 已走过一段后把身后的点当成"下一个点"，导致往回走。
        nearest = min(
            range(len(waypoints)),
            key=lambda index: current.distance_to(waypoints[index]),
        )
        for coordinate in waypoints[nearest:]:
            if current.distance_to(coordinate) > self._arrival_dead_zone:
                return coordinate
        return waypoints[-1]

    def __str__(self) -> str:
        return (
            f"RouteStrategy(arrival_dead_zone={self._arrival_dead_zone}, "
            f"horizontal_dead_zone={self._horizontal_dead_zone})"
        )


def make_strategy(
    *,
    arrival_dead_zone: int = DEFAULT_ARRIVAL_DEAD_ZONE,
    horizontal_dead_zone: int = DEFAULT_HORIZONTAL_DEAD_ZONE,
) -> RouteStrategy:
    """便捷构造函数。"""
    return RouteStrategy(
        arrival_dead_zone=arrival_dead_zone,
        horizontal_dead_zone=horizontal_dead_zone,
    )
