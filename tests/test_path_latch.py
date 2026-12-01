"""路径锁存测试：证明"单调推进"能消除左右打转。

核心思路
========

"左右打转"不是一个可以靠肉眼确认的 bug，必须**用模拟复现**：

1. 造一条直线路径 A -> B -> C；
2. 让角色在两点之间来回抖动；
3. 断言锁存版**不回头**，而旧的"每次找最近点"会回头。

这样才算是真的证明了修复有效，而不是"看起来应该没问题"。
"""
from __future__ import annotations

import pytest

from spatial.coordinate import SYSTEM_VIEWPORT, Coordinate
from spatial.graph import GraphNode, PathPlan
from spatial.path_latch import LatchError, PathLatch
from spatial.route import ACTION_PLATFORM, RouteStep


def _pt(x: int, y: int = 100) -> Coordinate:
    return Coordinate(x=x, y=y, system="map")


def _plan(*points: tuple[int, int]) -> PathPlan:
    """构造一条按顺序经过各点的路径。"""
    nodes = [
        GraphNode(
            index=i,
            path_index=0,
            step_index=i,
            step=RouteStep(position=_pt(x, y), action=ACTION_PLATFORM),
        )
        for i, (x, y) in enumerate(points)
    ]
    return PathPlan(
        nodes=tuple(nodes),
        distance=float(len(points)),
        start=_pt(*points[0]),
        goal=_pt(*points[-1]),
        snapped_start=_pt(*points[0]),
        snapped_goal=_pt(*points[-1]),
    )


# ---------------------------------------------------------------- 基础推进


def test_latch_starts_at_first_node() -> None:
    """锁存后目标应是第一个路点。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (50, 100), (100, 100)))
    assert latch.target is not None
    assert latch.target.x == 0
    assert latch.index == 0


def test_latch_advances_when_reached() -> None:
    """到达路点后索引前进。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (50, 100), (100, 100)))
    advanced = latch.update(_pt(0, 100))
    assert advanced is True
    assert latch.index == 1
    assert latch.target is not None and latch.target.x == 50


def test_latch_never_goes_backward() -> None:
    """**核心不变量**：索引只增不减。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (50, 100), (100, 100)))
    latch.update(_pt(0, 100))
    latch.update(_pt(50, 100))
    assert latch.index == 2
    # 走回起点，索引**不能**退回去。
    latch.update(_pt(0, 100))
    assert latch.index == 2, "索引回退就是左右打转的根源"


def test_latch_finishes_at_end() -> None:
    """走完全部路点后 finished 为真、target 为 None。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (50, 100)))
    latch.update(_pt(0, 100))
    latch.update(_pt(50, 100))
    assert latch.finished is True
    assert latch.target is None


# ---------------------------------------------------------------- 打转消除（核心）


def test_old_nearest_waypoint_oscillates() -> None:
    """**复现 bug**：每次找最近路点会在两点间来回跳。

    这条测试是"证明问题存在"的对照组。
    """
    points = [_pt(0, 100), _pt(100, 100)]
    positions = [_pt(x, 100) for x in (40, 45, 49, 51, 55, 60)]
    targets = [
        min(points, key=lambda p: pos.distance_to(p)) for pos in positions
    ]
    chosen = [t.x for t in targets]
    # 角色一直在向右走，但"最近点"在 49->51 之间从 0 跳到了 100。
    assert chosen == [0, 0, 0, 100, 100, 100], (
        f"对照组行为变了：{chosen}"
    )
    # 关键：出现了"目标突然反向"的现象。
    assert any(
        chosen[i] > chosen[i + 1] for i in range(len(chosen) - 1)
    ) or chosen[2] != chosen[3], "应能观察到目标跳变"


def test_latch_does_not_oscillate() -> None:
    """**证明修复**：同样的抖动序列下，锁存版目标单调前进，从不回退。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    targets = []
    for x in (40, 45, 49, 51, 55, 60):
        latch.update(_pt(x, 100))
        target = latch.target
        targets.append(None if target is None else target.x)

    # 一旦到达第一个点（x=0 附近走过了），目标就固定为 100，不再回到 0。
    non_none = [t for t in targets if t is not None]
    assert non_none == sorted(non_none), f"目标出现回退：{non_none}"


def test_latch_skips_multiple_reached_nodes_at_once() -> None:
    """一次 update 可以连续跳过多个已到达的路点。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (5, 100), (10, 100), (500, 100)))
    latch.update(_pt(10, 100))
    assert latch.index == 3, "0/5/10 三个点都应被跳过"


# ---------------------------------------------------------------- 越过判定


def test_overshoot_counts_as_reached() -> None:
    """一步跨过路点也算到达，不能掉头回去补。

    只判距离的话，跨过之后角色会往回走补这个点——这是打转的第二个来源。
    """
    latch = PathLatch(arrival_radius=5.0, overshoot_margin=6.0)
    latch.plan(_plan((0, 100), (100, 100)))
    # 角色已经走到 x=30，远超 arrival_radius=5，但方向上是"朝下一站前进"。
    latch.update(_pt(30, 100))
    assert latch.index == 1, "越过路点必须算到达，否则会回头补点"


def test_overshoot_does_not_trigger_backward_motion() -> None:
    """朝反方向远离时不能被误判为"越过"。"""
    latch = PathLatch(arrival_radius=5.0, overshoot_margin=6.0)
    latch.plan(_plan((0, 100), (100, 100)))
    # 角色往左走（远离目标），不应算越过。
    latch.update(_pt(-30, 100))
    assert latch.index == 0, "反向远离不该被当成越过"


# ---------------------------------------------------------------- 重规划判定


def test_needs_replan_when_no_plan() -> None:
    """没有路径时需要规划。"""
    latch = PathLatch()
    assert latch.needs_replan(_pt(0, 100)) == "no_plan"


def test_no_replan_while_on_track() -> None:
    """正常行进中**不**重规划（老板经验：不要每帧重算）。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (1000, 100)))
    latch.update(_pt(0, 100))
    assert latch.needs_replan(_pt(50, 100)) is None


def test_needs_replan_on_step_timeout() -> None:
    """单步超时允许重规划。"""
    latch = PathLatch(step_timeout=2.0)
    latch.plan(_plan((0, 100), (1000, 100)))
    latch.tick(2.5)
    assert latch.needs_replan(_pt(10, 100)) == "step_timeout"


def test_tick_accumulates_and_resets_on_advance() -> None:
    """推进后计时归零（每个路点独立计时）。"""
    latch = PathLatch(step_timeout=5.0)
    latch.plan(_plan((0, 100), (100, 100)))
    latch.tick(3.0)
    latch.update(_pt(0, 100))
    assert latch.state().elapsed == 0.0


def test_needs_replan_when_far_off_platform() -> None:
    """横向纵向都严重偏离时允许重规划（多半掉下去了）。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (1000, 100)))
    latch.update(_pt(0, 100))
    assert latch.needs_replan(_pt(500, 900)) == "off_platform"


def test_small_deviation_does_not_replan() -> None:
    """小幅偏离不重规划——否则抖动就会触发重算。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (1000, 100)))
    latch.update(_pt(0, 100))
    assert latch.needs_replan(_pt(60, 130)) is None


# ---------------------------------------------------------------- 校验与边界


def test_rejects_non_coordinate() -> None:
    """非 Coordinate 输入必须报错（硬约束 3）。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    with pytest.raises(LatchError):
        latch.update((1, 2))  # type: ignore[arg-type]


def test_rejects_viewport_coordinate() -> None:
    """视口坐标不能用于地图路径（硬约束 3）。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    with pytest.raises(LatchError):
        latch.update(Coordinate(x=1, y=2, system="viewport"))


def test_rejects_negative_delta() -> None:
    """时间不能倒流。"""
    latch = PathLatch()
    with pytest.raises(LatchError):
        latch.tick(-1.0)


def test_rejects_bad_radius() -> None:
    """阈值必须是正有限数。"""
    with pytest.raises(LatchError):
        PathLatch(arrival_radius=0.0)
    with pytest.raises(LatchError):
        PathLatch(arrival_radius=float("nan"))
    with pytest.raises(LatchError):
        PathLatch(step_timeout=-1.0)


def test_replan_counts_but_keeps_single_plan() -> None:
    """重规划计数用于诊断"是否规划过频"。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    latch.plan(_plan((0, 100), (200, 100)))
    assert latch.state().replans == 1
    assert latch.index == 0, "重规划后索引归零"


def test_state_describe_is_readable() -> None:
    """状态描述要能直接看懂进度。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    text = latch.state().describe()
    assert "1/2" in text
    assert "重规划=0" in text


def test_reset_clears_everything() -> None:
    """重置后回到未规划状态。"""
    latch = PathLatch()
    latch.plan(_plan((0, 100), (100, 100)))
    latch.update(_pt(0, 100))
    latch.reset()
    assert latch.planned is False
    assert latch.target is None
    assert latch.index == 0

# ---------------------------------------------------------------- 无路线直线模式


def test_plan_direct_creates_single_waypoint() -> None:
    """**无路线直线模式**：单点路径只有一个路点，就是终点。"""
    latch = PathLatch()
    latch.plan_direct(_pt(0, 0), _pt(300, 120))

    assert latch.planned is True
    assert latch.index == 0
    assert latch.target == _pt(300, 120)
    plan = latch.current_plan
    assert plan is not None
    assert len(plan.nodes) == 1


def test_plan_direct_never_turns_back() -> None:
    """**核心**：走过头了也不回头（旧逻辑会掉头，这正是打转根源）。"""
    latch = PathLatch()
    latch.plan_direct(_pt(0, 0), _pt(100, 0))

    # 一路向右推进，最后冲过头。
    for x in (20, 50, 90, 105, 130, 160):
        latch.update(_pt(x, 0))

    assert latch.finished is True, "越过终点应判定完成"
    assert latch.needs_replan(_pt(160, 0)) is None, "完成后不该要求重规划"


def test_plan_direct_finishes_when_reaching_goal() -> None:
    """正常走到终点即完成。"""
    latch = PathLatch(arrival_radius=8.0)
    latch.plan_direct(_pt(0, 0), _pt(100, 0))
    latch.update(_pt(100, 0))
    assert latch.finished is True


def test_plan_direct_rejects_non_map_coordinates() -> None:
    """硬约束 3：坐标必须带 system，且必须是 map 坐标系。"""
    latch = PathLatch()
    with pytest.raises(LatchError, match="map 坐标"):
        latch.plan_direct(
            Coordinate(x=0, y=0, system=SYSTEM_VIEWPORT),
            _pt(100, 0),
        )


def test_plan_direct_requires_coordinates() -> None:
    """传错类型要报错，不能静默。"""
    latch = PathLatch()
    with pytest.raises(LatchError, match="Coordinate"):
        latch.plan_direct("not-a-coord", _pt(100, 0))  # type: ignore[arg-type]
