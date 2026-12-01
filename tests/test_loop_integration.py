"""P0-3 引擎接线测试：验证 PathLatch / RopeLatch 真的接进了闭环执行器。

为什么单测不够
==============

`test_path_latch.py` 证明锁存器**自己**不回头，
但它证明不了"runner 会用它"。当年 `LayeredSelfLocator` 就是这样：
模块写好测好，却因为没接进 `runner.py`，真机跑的一直是旧链路。

所以本文件用**真实 `ClosedLoopRunner`** 跑完整循环，
断言它确实按锁存路点推进、且不会左右打转。
"""
from __future__ import annotations

import pytest

from decision.strategy import make_strategy
from loop.runner import ClosedLoopRunner, LoopError, LoopLimits
from spatial.coordinate import Coordinate
from spatial.graph import GraphNode, PathPlan
from spatial.path_latch import PathLatch
from spatial.route import ACTION_PLATFORM, RouteStep


def _pt(x: int, y: int) -> Coordinate:
    return Coordinate(x=x, y=y, system="map")


class FakePlanner:
    """记录被调用次数的规划器（验证"绝不每帧重算"）。"""

    def __init__(self, points: list[tuple[int, int]]) -> None:
        self.calls: list[tuple[Coordinate, Coordinate]] = []
        self._points = points

    def find_path(self, start: Coordinate, goal: Coordinate) -> PathPlan:
        self.calls.append((start, goal))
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


class FailingPlanner:
    """总是抛异常的规划器（验证失败不崩）。"""

    def find_path(self, start: Coordinate, goal: Coordinate) -> PathPlan:
        raise RuntimeError("模拟寻路失败：角色不在任何路线附近")


# ---------------------------------------------------------------- 校验


def test_rejects_planner_without_find_path() -> None:
    """planner 必须有 find_path 方法（鸭子类型校验）。"""
    from tests.test_closed_loop import _build_runner

    runner, backend, capture, validator = _build_runner()
    with pytest.raises(LoopError, match="find_path"):
        ClosedLoopRunner(
            capture=capture,
            locator=runner.locator,
            mapper=runner.mapper,
            backend=backend,
            validator=validator,
            strategy=make_strategy(),
            planner=object(),
        )


def test_latch_without_planner_enters_direct_mode() -> None:
    """锁存器 + 无规划器 = **无路线直线测试模式**（不是错误）。

    老板明确要求：验证防打转不该依赖特定地图路线文件。
    所以"只给锁存器不给 planner"是合法配置，
    此时把终点本身当唯一路点塞进锁存器。
    """
    from tests.test_closed_loop import _build_runner

    runner, backend, capture, validator = _build_runner()
    latch = PathLatch()
    loop = ClosedLoopRunner(
        capture=capture,
        locator=runner.locator,
        mapper=runner.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=2),
        sleep=lambda _s: None,
        path_latch=latch,
    )
    result = loop.run(_pt(300, 120))
    assert result.steps, "直线模式应能正常执行"
    assert latch.planned is True, "应自动锁存单点路径"


def test_rejects_bad_rope_latch() -> None:
    """rope_latch 类型不对要报错。"""
    from tests.test_closed_loop import _build_runner

    runner, backend, capture, validator = _build_runner()
    with pytest.raises(LoopError, match="rope_latch"):
        ClosedLoopRunner(
            capture=capture,
            locator=runner.locator,
            mapper=runner.mapper,
            backend=backend,
            validator=validator,
            strategy=make_strategy(),
            rope_latch="not-a-latch",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------- 接入行为


def test_runner_uses_latched_waypoint() -> None:
    """**核心**：runner 朝锁存路点走，而不是直接朝终点走。

    构造一条 L 形路径：起点 (60,120) -> 中间点 (60,60) -> 终点 (200,60)。
    若直接朝终点走，第一步会是 right（因为 dx>0）；
    若朝锁存路点走，第一步应该是 up（先纵向对齐中间点）。
    """
    from tests.test_closed_loop import _build_runner

    planner = FakePlanner([(60, 120), (60, 60), (200, 60)])
    latch = PathLatch(arrival_radius=8.0)

    runner, backend, _capture, _validator = _build_runner()
    runner = ClosedLoopRunner(
        capture=_capture,
        locator=runner.locator,
        mapper=runner.mapper,
        backend=backend,
        validator=_validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=1),
        sleep=lambda _s: None,
        planner=planner,
        path_latch=latch,
    )
    result = runner.run(_pt(200, 60))
    assert result.steps, "应该至少执行一步"
    first = result.steps[0]
    # 记录里必须带上路点信息。
    assert first.waypoint is not None, "循环记录必须记录朝哪个路点走"
    assert first.waypoint_index >= 1


def test_planner_called_only_once_when_path_valid() -> None:
    r"""**核心**：路径有效时 A* 只算一次，绝不每帧重算。"""
    from tests.test_closed_loop import _build_runner

    planner = FakePlanner([(60, 120), (100, 120), (200, 120)])
    latch = PathLatch(arrival_radius=8.0)

    runner, backend, capture, validator = _build_runner()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=runner.locator,
        mapper=runner.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=3),
        sleep=lambda _s: None,
        planner=planner,
        path_latch=latch,
    )
    runner.run(_pt(200, 120))
    assert len(planner.calls) == 1, (
        f"A* 被调用了 {len(planner.calls)} 次；路径有效时应该只算一次"
    )


def test_planner_failure_falls_back_to_direct() -> None:
    """规划失败时退化为直线逼近，不能崩掉整轮执行。"""
    from tests.test_closed_loop import _build_runner

    runner, backend, capture, validator = _build_runner()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=runner.locator,
        mapper=runner.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=2),
        sleep=lambda _s: None,
        planner=FailingPlanner(),
        path_latch=PathLatch(),
    )
    result = runner.run(_pt(200, 120))
    # 不应因规划失败而抛异常；应该照常执行（直线逼近）。
    assert result.iterations >= 1


def test_no_planner_keeps_old_behavior() -> None:
    """不注入 planner 时保持旧行为（兼容既有调用方与测试）。

    无锁存器时 `waypoint` 直接等于终点、序号为 0——
    这不是"没记录"，而是"朝终点走"的显式表达，方便审计时区分两种模式。
    """
    from tests.test_closed_loop import _build_runner

    runner, _backend, _capture, _validator = _build_runner()
    result = runner.run(_pt(120, 120))
    assert result.steps
    for step in result.steps:
        assert step.waypoint == step.target, "无 planner 时应朝终点走"
        assert step.waypoint_index == 0, "无 planner 时路点序号应为 0"


def test_latch_advances_and_records_index() -> None:
    """路点序号应随推进递增，可用于事后审计"走了第几个点"。"""
    from tests.test_closed_loop import _build_runner

    planner = FakePlanner([(60, 120), (70, 120), (80, 120), (200, 120)])
    latch = PathLatch(arrival_radius=5.0)

    runner, backend, capture, validator = _build_runner()
    runner = ClosedLoopRunner(
        capture=capture,
        locator=runner.locator,
        mapper=runner.mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=4),
        sleep=lambda _s: None,
        planner=planner,
        path_latch=latch,
    )
    result = runner.run(_pt(200, 120))
    indexes = [s.waypoint_index for s in result.steps if s.waypoint_index > 0]
    assert indexes, "应记录到路点序号"
    assert indexes == sorted(indexes), f"路点序号必须单调递增，实际：{indexes}"

# ---------------------------------------------------------------- 日志可观测性


def test_log_line_includes_waypoint_index() -> None:
    """**真机验收依赖它**：日志必须打印路点序号。

    为什么这条必须有测试：真机验证指南让用户看日志里的 `waypoint_index`
    判断有没有打转。如果字段没被打印，用户就只能靠肉眼——
    而肉眼最容易漏判"左右摆"这种细微现象。

    这个疏漏真实发生过：字段加进 LoopStep 了，但 `__str__` 忘了输出，
    指南里却已经让用户去找它。
    """
    from loop.runner import LoopStep

    step = LoopStep(
        index=1,
        world=_pt(61, 120),
        target=_pt(500, 300),
        dx=439,
        dy=180,
        key="right",
        reason="水平移动",
        hold_seconds=0.1,
        world_after=_pt(62, 120),
        stuck=False,
        jump_key=None,
        jump_hold_seconds=0.0,
        confidence=0.9,
        source="minimap",
        minimap_x=61.0,
        minimap_y=120.0,
        waypoint=_pt(90, 120),
        waypoint_index=2,
    )
    text = str(step)
    assert "wp#2" in text, f"日志里没有路点序号，用户无法判断是否打转：{text}"
    assert "(90, 120)" in text, f"日志里没有路点坐标：{text}"


def test_log_line_without_waypoint_stays_clean() -> None:
    """无路点时不打印空字段（避免日志里出现 `wp#0@None` 这种噪声）。"""
    from loop.runner import LoopStep

    step = LoopStep(
        index=1,
        world=_pt(61, 120),
        target=_pt(120, 120),
        dx=59,
        dy=0,
        key="right",
        reason="水平移动",
        hold_seconds=0.1,
        world_after=_pt(62, 120),
        stuck=False,
        jump_key=None,
        jump_hold_seconds=0.0,
        confidence=0.9,
        source="minimap",
        minimap_x=61.0,
        minimap_y=120.0,
    )
    text = str(step)
    assert "wp#" not in text, f"无路点时不该出现路点字段：{text}"
    assert "None" not in text or "jump=None" in text
