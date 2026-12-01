"""阶段 4 第二部分：decision/strategy.py 跑图策略测试。

覆盖验收点：
- 方向键判定：主轴优先（|dx| >= |dy| 走水平，否则走垂直）；
- 到达死区：进入死区不按键；
- 只接受 map 坐标（硬约束 3），viewport 坐标被拒绝；
- 沿路径规划逐点推进（decide_toward_plan / next_waypoint）；
- 决策理由非空（验收门要求循环日志含决策理由）；
- 不做打怪：策略输出里没有任何攻击意图。
"""

from __future__ import annotations

import inspect
import re

import pytest

from decision.strategy import (
    DIRECTION_KEYS,
    KEY_DOWN,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_UP,
    REASON_ARRIVED,
    REASON_HORIZONTAL,
    REASON_VERTICAL,
    Decision,
    RouteStrategy,
    StrategyError,
    make_strategy,
)
from spatial.coordinate import Coordinate
from spatial.graph import PathPlan
from spatial.minimap_map import AffineMinimapMapper, MinimapCalibration
from spatial.route import RouteStep


def _map(x: int, y: int) -> Coordinate:
    return Coordinate.map_point(x, y)


def _plan(points: list[tuple[int, int]]) -> PathPlan:
    """构造一个只含途经点的 PathPlan（不建图，直接测策略）。"""
    nodes = []
    for index, (x, y) in enumerate(points):
        step = RouteStep(position=_map(x, y), action="platform")
        nodes.append(
            __import__("spatial.graph", fromlist=["GraphNode"]).GraphNode(
                index=index, path_index=0, step_index=index, step=step
            )
        )
    return PathPlan(
        nodes=tuple(nodes),
        distance=0.0,
        start=nodes[0].position,
        goal=nodes[-1].position,
        snapped_start=nodes[0].position,
        snapped_goal=nodes[-1].position,
    )


def test_direction_keys_constant() -> None:
    """方向键集合必须是四个方向键。"""
    assert set(DIRECTION_KEYS) == {"left", "right", "up", "down"}


def test_decide_right_when_target_on_right() -> None:
    """目标在右边就按 right。"""
    decision = make_strategy().decide(_map(10, 10), _map(20, 10))
    assert isinstance(decision, Decision)
    assert decision.key == KEY_RIGHT
    assert decision.reason == REASON_HORIZONTAL
    assert not decision.arrived
    assert decision.distance == pytest.approx(10.0)


def test_decide_left_when_target_on_left() -> None:
    """目标在左边就按 left。"""
    decision = make_strategy().decide(_map(20, 10), _map(10, 10))
    assert decision.key == KEY_LEFT
    assert decision.reason == REASON_HORIZONTAL


def test_decide_down_when_target_y_larger() -> None:
    """地图 y 轴向下为正（实测）：目标 y 更大 = 更靠下 -> down。"""
    decision = make_strategy().decide(_map(10, 10), _map(10, 30))
    assert decision.key == KEY_DOWN
    assert decision.reason == REASON_VERTICAL


def test_decide_up_when_target_y_smaller() -> None:
    """目标 y 更小 = 更靠上 -> up。"""
    decision = make_strategy().decide(_map(10, 30), _map(10, 10))
    assert decision.key == KEY_UP
    assert decision.reason == REASON_VERTICAL


def test_vertical_key_matches_spatial_flip_y_convention() -> None:
    """跨层一致性：纵向按键必须与 spatial 的 y 轴方向约定同向。

    spatial 的世界坐标 y 与屏幕同向、**向下**为正（flip_y=False，实测结论）：
    世界 y 越大 -> 小地图像素 y 越大 -> 屏幕上越靠下。所以"目标世界 y 更大"
    必须按 down。

    这条不变量此前按"世界 y 向上为正"写成 up，与真实客户端相反：
    纵向按键与画面方向相反（水平轴正确，所以只在纵向暴露）。
    """
    mapper = AffineMinimapMapper(
        MinimapCalibration(
            origin_x=-940.0,
            origin_y=-866.0,
            scale_x=3.629,
            scale_y=2.135,
            flip_y=False,
        )
    )
    lower = Coordinate.map_point(0, -800)
    higher = Coordinate.map_point(0, -400)

    # spatial 侧：世界 y 更大的点，在小地图像素上更靠下（像素 y 更大）。
    _, lower_py = mapper.to_minimap(lower)
    _, higher_py = mapper.to_minimap(higher)
    assert higher_py > lower_py

    # decision 侧：朝世界 y 更大的目标走，就是朝屏幕下方走 -> down。
    strategy = make_strategy()
    assert strategy.decide(lower, higher).key == KEY_DOWN
    assert strategy.decide(higher, lower).key == KEY_UP


def test_horizontal_priority_ignores_larger_vertical_gap() -> None:
    """水平优先：即使 |dy| 远大于 |dx|，只要 |dx| 超过死区就先横走。

    这正是实战暴露的 bug：目标在左上方（dx=-336, dy=428）时，旧实现按
    "绝对距离大的轴优先"连按 5 次 up，结果被地形卡死。平地上横走永远可行，
    纵向位移却依赖绳子/台阶，所以必须先把水平对齐。
    """
    decision = make_strategy().decide(_map(0, 0), _map(-336, 428))
    assert decision.key == KEY_LEFT
    assert decision.reason == REASON_HORIZONTAL


def test_vertical_only_after_horizontal_alignment() -> None:
    """|dx| 进入死区后才爬绳子（此时即使 |dy| 很小也走纵向）。"""
    strategy = make_strategy()
    # |dx| = 5 <= 15 -> 水平已对齐 -> 纵向（y 向下为正：dy>0 -> down）。
    assert strategy.decide(_map(0, 0), _map(5, 5)).key == KEY_DOWN
    assert strategy.decide(_map(5, 5), _map(0, 0)).key == KEY_UP


def test_horizontal_dead_zone_boundary() -> None:
    """死区边界：|dx| == 死区 -> 纵向；|dx| == 死区 + 1 -> 横向。"""
    strategy = make_strategy(horizontal_dead_zone=15)
    assert strategy.decide(_map(0, 0), _map(15, 100)).key == KEY_DOWN
    assert strategy.decide(_map(0, 0), _map(16, 100)).key == KEY_RIGHT
    assert strategy.decide(_map(0, 0), _map(-15, 100)).key == KEY_DOWN
    assert strategy.decide(_map(0, 0), _map(-16, 100)).key == KEY_LEFT


def test_fully_aligned_but_not_arrived_still_presses() -> None:
    """纵向完全对齐、横向在死区内但未到达时，必须继续横走收掉剩余 dx。

    否则会陷入"不按键但也没到达"的死循环（决策层返回 None 会被当成到达）。
    """
    strategy = make_strategy()
    decision = strategy.decide(_map(0, 0), _map(10, 0))
    assert decision.key == KEY_RIGHT
    assert not decision.arrived
    assert strategy.decide(_map(10, 0), _map(0, 0)).key == KEY_LEFT


def test_horizontal_dead_zone_validation() -> None:
    """水平死区非法必须报错。"""
    with pytest.raises(StrategyError, match="必须是整数"):
        RouteStrategy(horizontal_dead_zone=1.5)  # type: ignore[arg-type]
    with pytest.raises(StrategyError, match="不能为负"):
        RouteStrategy(horizontal_dead_zone=-1)


def test_arrival_dead_zone_returns_no_key() -> None:
    """进入死区不按键，避免目标点附近抖动。"""
    strategy = make_strategy()
    decision = strategy.decide(_map(10, 10), _map(11, 10))
    assert decision.key is None
    assert decision.arrived
    assert decision.reason == REASON_ARRIVED


def test_exact_position_counts_as_arrived() -> None:
    decision = make_strategy().decide(_map(10, 10), _map(10, 10))
    assert decision.key is None
    assert decision.distance == 0.0


def test_custom_dead_zone() -> None:
    """死区可显式放宽。"""
    strategy = make_strategy(arrival_dead_zone=5)
    assert strategy.arrival_dead_zone == 5
    assert strategy.decide(_map(10, 10), _map(14, 10)).arrived


def test_dead_zone_validation() -> None:
    """死区非法必须报错。"""
    with pytest.raises(StrategyError, match="必须是整数"):
        RouteStrategy(arrival_dead_zone=1.5)  # type: ignore[arg-type]
    with pytest.raises(StrategyError, match="不能为负"):
        RouteStrategy(arrival_dead_zone=-1)


def test_rejects_viewport_coordinates() -> None:
    """硬约束 3：策略只接受 map 坐标。"""
    strategy = make_strategy()
    with pytest.raises(StrategyError, match="只接受 map 坐标"):
        strategy.decide(Coordinate.viewport_point(10, 10), _map(20, 10))
    with pytest.raises(StrategyError, match="只接受 map 坐标"):
        strategy.decide(_map(10, 10), Coordinate.viewport_point(20, 10))
    with pytest.raises(StrategyError, match="必须是 Coordinate"):
        strategy.decide((10, 10), _map(20, 10))  # type: ignore[arg-type]


def test_decision_requires_reason() -> None:
    """决策理由不能为空（验收门要求日志含决策理由）。"""
    with pytest.raises(StrategyError, match="reason 不能为空"):
        Decision(
            key=KEY_RIGHT,
            reason="",
            current=_map(0, 0),
            target=_map(10, 0),
            distance=10.0,
        )


def test_decision_rejects_unknown_key() -> None:
    """非方向键的 key 必须被拒绝。"""
    with pytest.raises(StrategyError, match="key 必须是方向键或 None"):
        Decision(
            key="attack",
            reason="x",
            current=_map(0, 0),
            target=_map(10, 0),
            distance=10.0,
        )


def test_next_waypoint_skips_reached_points() -> None:
    """next_waypoint 返回第一个尚未到达的途经点。"""
    strategy = make_strategy()
    plan = _plan([(0, 0), (5, 0), (10, 0)])
    assert strategy.next_waypoint(_map(0, 0), plan) == _map(5, 0)
    assert strategy.next_waypoint(_map(5, 0), plan) == _map(10, 0)
    # 全部到达时返回终点。
    assert strategy.next_waypoint(_map(10, 0), plan) == _map(10, 0)


def test_decide_toward_plan_walks_next_waypoint() -> None:
    """朝规划的下一个途经点决策，而不是直接朝终点（避免穿墙）。"""
    strategy = make_strategy()
    plan = _plan([(0, 0), (5, 0), (5, 20)])
    decision = strategy.decide_toward_plan(_map(0, 0), plan)
    assert decision.key == KEY_RIGHT
    assert decision.target == _map(5, 0)


def test_decide_toward_plan_rejects_bad_plan() -> None:
    with pytest.raises(StrategyError, match="plan 必须是 PathPlan"):
        make_strategy().decide_toward_plan(_map(0, 0), "not-a-plan")  # type: ignore[arg-type]


def test_strategy_is_pure_no_side_effects() -> None:
    """同样的输入必须给出同样的输出（策略里不允许随机/状态）。"""
    strategy = make_strategy()
    first = strategy.decide(_map(0, 0), _map(10, 3))
    second = strategy.decide(_map(0, 0), _map(10, 3))
    assert (first.key, first.reason, first.distance) == (
        second.key,
        second.reason,
        second.distance,
    )


def test_strategy_has_no_combat_logic() -> None:
    """本阶段不做打怪：策略模块不得出现攻击相关标识。"""
    source = inspect.getsource(__import__("decision.strategy", fromlist=["*"]))
    # 用词边界匹配，避免 "template" 命中 "mp" 这类子串误报。
    forbidden = ("attack", "combat", "hp", "mp", "monster", "kill", "damage")
    offenders = [
        word for word in forbidden if re.search(rf"\b{word}\b", source, re.IGNORECASE)
    ]
    assert offenders == [], f"阶段 4 第二部分不应含打怪逻辑，发现：{offenders}"


def test_str_forms() -> None:
    assert "RouteStrategy" in str(make_strategy())
    assert "Decision" in str(make_strategy().decide(_map(0, 0), _map(10, 0)))
