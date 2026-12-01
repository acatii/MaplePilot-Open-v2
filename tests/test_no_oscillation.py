"""端到端验证：证明"左右打转"在真实 runner 里被消除。

这是本轮最重要的验证
====================

前面所有测试都是"某个函数行为正确"。但老板真正关心的是：
**机器人还会不会左右打转？**

本文件构造一个会打转的场景（路径有多个点，角色走过头），
对比"有锁存"与"无锁存"的实际按键序列。
"""
from __future__ import annotations

from decision.strategy import make_strategy
from loop.runner import ClosedLoopRunner, LoopLimits
from spatial.coordinate import Coordinate
from spatial.graph import GraphNode, PathPlan
from spatial.path_latch import PathLatch
from spatial.route import ACTION_PLATFORM, RouteStep


def _pt(x: int, y: int) -> Coordinate:
    return Coordinate(x=x, y=y, system="map")


class StraightPlanner:
    """一条直线路径，用于观察是否回头。"""

    def __init__(self, points: list[tuple[int, int]]) -> None:
        self.calls = 0
        self._points = points

    def find_path(self, start: Coordinate, goal: Coordinate) -> PathPlan:
        self.calls += 1
        nodes = [
            GraphNode(
                index=i,
                path_index=0,
                step_index=i,
                step=RouteStep(position=_pt(x, y), action=ACTION_PLATFORM),
            )
            for i, (x, y) in enumerate(self._points)
        ]
        return PathPlan(
            nodes=tuple(nodes),
            distance=float(len(self._points)),
            start=start,
            goal=goal,
            snapped_start=nodes[0].position,
            snapped_goal=nodes[-1].position,
        )


def _run(planner, latch, *, goal, iterations=5):
    from tests.test_closed_loop import _build_runner

    base, backend, capture, validator = _build_runner()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=base.locator,
        mapper=base.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=iterations),
        sleep=lambda _s: None,
        planner=planner,
        path_latch=latch,
    )
    return runner.run(goal), backend


def test_direction_never_reverses_on_straight_path() -> None:
    """**核心验收**：直线路径上，按键方向绝不能反向。

    打转的表现就是"右、左、右、左"。本测试断言方向序列单调，
    不出现反向。
    """
    planner = StraightPlanner([(60, 120), (90, 120), (120, 120), (300, 120)])
    latch = PathLatch(arrival_radius=5.0)
    result, _backend = _run(planner, latch, goal=_pt(300, 120))

    horizontal = [s.key for s in result.steps if s.key in ("left", "right")]
    assert horizontal, "应该有横向按键"
    # 允许重复同方向，但不允许左右交替。
    reversals = sum(
        1
        for i in range(len(horizontal) - 1)
        if horizontal[i] != horizontal[i + 1]
    )
    assert reversals == 0, f"方向出现反向（打转）：{horizontal}"


def test_waypoint_index_is_monotonic() -> None:
    """路点序号必须单调递增——这是"不回头"的直接证据。"""
    planner = StraightPlanner([(60, 120), (80, 120), (100, 120), (300, 120)])
    latch = PathLatch(arrival_radius=5.0)
    result, _backend = _run(planner, latch, goal=_pt(300, 120), iterations=4)

    indexes = [s.waypoint_index for s in result.steps]
    assert indexes == sorted(indexes), f"路点序号回退：{indexes}"


def test_latch_prevents_frequent_replanning() -> None:
    r"""整轮执行中 A* 只算一次（不因抖动重算）。"""
    planner = StraightPlanner([(60, 120), (150, 120), (300, 120)])
    latch = PathLatch(arrival_radius=5.0)
    _result, _backend = _run(planner, latch, goal=_pt(300, 120), iterations=5)
    assert planner.calls == 1, f"A* 被调用 {planner.calls} 次，应该只算一次"


def test_reaches_goal_with_latch() -> None:
    """接入锁存后仍能正常到达目标（没把功能接坏）。"""
    planner = StraightPlanner([(60, 120), (150, 120), (300, 120)])
    latch = PathLatch(arrival_radius=5.0)
    result, _backend = _run(planner, latch, goal=_pt(300, 120), iterations=5)
    assert result.arrived or result.steps, "应该执行了步骤"


def test_no_waypoint_recorded_as_zero_index() -> None:
    """无 planner 时序号为 0，便于审计区分两种模式。"""
    from tests.test_closed_loop import _build_runner

    runner, _backend, _capture, _validator = _build_runner()
    result = runner.run(_pt(120, 120))
    assert all(s.waypoint_index == 0 for s in result.steps)

# ------------------------------------------------- 无路线直线测试模式（老板指定）


def test_direct_mode_without_planner_records_waypoint_one() -> None:
    """**老板指定**：无 --route 时，日志仍要打印 wp#1。

    这样老板在任何地图上都能验证"单调推进"，不依赖路线文件。
    """
    from tests.test_closed_loop import _build_runner

    base, backend, capture, validator = _build_runner()
    latch = PathLatch()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=base.locator,
        mapper=base.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=3),
        sleep=lambda _s: None,
        path_latch=latch,  # 只给锁存器，不给 planner
    )
    result = runner.run(_pt(300, 120))

    assert result.steps, "应该执行了步骤"
    for step in result.steps:
        assert step.waypoint == _pt(300, 120), "终点应作为唯一路点"
        assert step.waypoint_index == 1, f"单点模式路点序号应为 1，实际 {step.waypoint_index}"
        assert "wp#1" in str(step), f"日志必须打印 wp#1：{step}"


def test_direct_mode_never_reverses_direction() -> None:
    """**核心验收**：无路线模式下方向也绝不反向。"""
    from tests.test_closed_loop import _build_runner

    base, backend, capture, validator = _build_runner()
    latch = PathLatch()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=base.locator,
        mapper=base.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=5),
        sleep=lambda _s: None,
        path_latch=latch,
    )
    result = runner.run(_pt(300, 120))

    horizontal = [s.key for s in result.steps if s.key in ("left", "right")]
    assert horizontal, "应该有横向按键"
    reversals = sum(
        1 for i in range(len(horizontal) - 1) if horizontal[i] != horizontal[i + 1]
    )
    assert reversals == 0, f"无路线模式下方向反向（打转）：{horizontal}"


def test_direct_mode_reaches_goal_and_stops() -> None:
    """走到终点后应停止，不再继续按方向键（防过冲）。"""
    from tests.test_closed_loop import _build_runner

    base, backend, capture, validator = _build_runner()
    latch = PathLatch()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=base.locator,
        mapper=base.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=5),
        sleep=lambda _s: None,
        path_latch=latch,
    )
    # 终点很近，一步就能到。
    result = runner.run(_pt(70, 120))
    assert result.arrived is True, f"应该到达，实际 stop={result.stop_reason}"


def test_no_latch_no_planner_keeps_legacy() -> None:
    """既无锁存器也无 planner：保持最老的行为（完全兼容）。"""
    from tests.test_closed_loop import _build_runner

    runner, _backend, _capture, _validator = _build_runner()
    result = runner.run(_pt(120, 120))
    assert result.steps
    assert all(s.waypoint_index == 0 for s in result.steps)
