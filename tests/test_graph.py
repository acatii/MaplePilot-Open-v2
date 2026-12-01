"""阶段 4 第二部分：spatial/graph.py 图搜索测试。

覆盖验收点：
- 建图正确性（节点数、walk 边、jump 边）；
- 同层直线寻路、跨层经 jumpup 寻路；
- 硬约束 3：只接受 map 坐标，viewport 坐标被拒绝；
- 吸附容差、不可达、空路线等错误路径；
- 真实地图（data/legacy 被 gitignore，缺失时跳过）。

合成数据的形状**刻意对齐真实地图的语义**（实测，见 spatial/README.md）：
jumpup 点的 rope_top 直接指向**目标平台**上的一个点，而不是绳子路线的起点；
绳子路线（rope path）是独立的竖直路径，其末端在真实数据里不与平台共坐标。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spatial.coordinate import Coordinate
from spatial.graph import (
    DEFAULT_SNAP_TOLERANCE,
    EDGE_JUMP,
    EDGE_WALK,
    GraphError,
    GraphNode,
    PathPlan,
    RouteGraph,
    build_graph,
)
from spatial.route import Route, RouteError, RoutePath, RouteStep, load_route

ROOT = Path(__file__).resolve().parents[1]
MAP_PATH = ROOT / "data" / "legacy" / "王冠之地-新.json"
MAP_AVAILABLE = MAP_PATH.is_file()
needs_map = pytest.mark.skipif(
    not MAP_AVAILABLE, reason="真实地图数据缺失（data/legacy 未纳入版本库）"
)


def _step(
    x: int, y: int, action: str = "platform", *, rope_top: tuple[int, int] | None = None
) -> RouteStep:
    return RouteStep(
        position=Coordinate.map_point(x, y),
        action=action,
        rope_top=None if rope_top is None else Coordinate.map_point(*rope_top),
    )


def _line_path(start: int, end: int, y: int, *, index: int = 0) -> RoutePath:
    """沿 x 轴生成一条水平平台路线（步长 1）。"""
    direction = 1 if end >= start else -1
    steps = tuple(_step(x, y) for x in range(start, end + direction, direction))
    return RoutePath(path_type="platform", steps=steps, index=index)


def _synthetic_route() -> Route:
    """两层平台：底层 y=10（x=5 是 jumpup），顶层 y=0。

    jumpup 的 rope_top 直接指向顶层 (5, 0)，与真实地图的 jumpup 语义一致。
    """
    bottom = RoutePath(
        path_type="platform",
        steps=tuple(
            _step(x, 10, "jumpup" if x == 5 else "platform", rope_top=(5, 0) if x == 5 else None)
            for x in range(0, 11)
        ),
        index=0,
    )
    top = _line_path(0, 10, 0, index=1)
    return Route(map_name="synthetic", source="<test>", paths=(bottom, top))


def _rope_route() -> Route:
    """一条独立的绳子路线（不与平台共坐标），复刻真实数据里的悬空末端。"""
    rope_steps = tuple(_step(98, y, "rope") for y in range(11, 24))
    rope = RoutePath(path_type="rope", steps=rope_steps, index=0)
    return Route(map_name="rope-only", source="<test>", paths=(rope,))


def test_build_graph_node_and_edge_counts() -> None:
    """节点数 = 全部路点数；walk 边双向，jump 边双向。"""
    route = _synthetic_route()
    graph = build_graph(route)
    assert len(graph.nodes) == route.step_count == 11 + 11
    walk = [edge for edge in graph.edges if edge.kind == EDGE_WALK]
    jump = [edge for edge in graph.edges if edge.kind == EDGE_JUMP]
    # 每条路线内部：n 个点 -> 2*(n-1) 条有向 walk 边。
    expected_walk = 2 * ((11 - 1) + (11 - 1))
    assert len(walk) == expected_walk
    # jump 边来自底层唯一的 jumpup 点 (5,10) -> 顶层 (5,0)，双向两条。
    assert len(jump) == 2
    assert all(edge.weight >= 0 for edge in graph.edges)


def test_graph_nodes_carry_path_and_step_index() -> None:
    """节点必须能回溯到具体路线与路点。"""
    graph = build_graph(_synthetic_route())
    first = graph.nodes[0]
    assert isinstance(first, GraphNode)
    assert first.path_index == 0 and first.step_index == 0
    assert first.position == Coordinate.map_point(0, 10)
    assert first.action == "platform"
    assert graph.nodes[-1].path_index == 1


def test_find_path_within_same_platform() -> None:
    """同层直线寻路：点数 = 起止距离 + 1。"""
    graph = build_graph(_synthetic_route())
    plan = graph.find_path(Coordinate.map_point(0, 10), Coordinate.map_point(4, 10))
    assert isinstance(plan, PathPlan)
    assert len(plan.nodes) == 5
    assert plan.distance == pytest.approx(4.0)
    assert plan.destination == Coordinate.map_point(4, 10)
    assert plan.waypoints[0] == Coordinate.map_point(0, 10)
    assert all(point.is_map for point in plan.waypoints)


def test_find_path_crosses_layers_via_jump() -> None:
    """跨层必须经 jump 边，不能凭空直达。"""
    graph = build_graph(_synthetic_route())
    plan = graph.find_path(Coordinate.map_point(0, 10), Coordinate.map_point(0, 0))
    # 直达直线距离是 10，但必须走到 (5,10) 再跳上 (5,0)，总距离更长。
    assert plan.distance > 10.0
    waypoints = plan.waypoints
    assert Coordinate.map_point(5, 10) in waypoints
    assert Coordinate.map_point(5, 0) in waypoints
    assert waypoints[-1] == Coordinate.map_point(0, 0)
    assert plan.snapped_start == Coordinate.map_point(0, 10)
    assert plan.snapped_goal == Coordinate.map_point(0, 0)


def test_jump_edge_is_bidirectional() -> None:
    """jump 边双向：既能上去也能下来（跑图探针需要原路返回）。"""
    graph = build_graph(_synthetic_route())
    up = graph.find_path(Coordinate.map_point(5, 10), Coordinate.map_point(5, 0))
    down = graph.find_path(Coordinate.map_point(5, 0), Coordinate.map_point(5, 10))
    assert len(up.nodes) == 2
    assert len(down.nodes) == 2
    assert up.distance == down.distance


def test_plan_steps_match_waypoints() -> None:
    """steps 与 waypoints 必须一一对应。"""
    graph = build_graph(_synthetic_route())
    plan = graph.find_path(Coordinate.map_point(1, 10), Coordinate.map_point(3, 10))
    assert len(plan.steps) == len(plan.waypoints)
    for step, point in zip(plan.steps, plan.waypoints, strict=True):
        assert step.position == point


def test_rope_path_endpoints_are_walkable() -> None:
    """绳子路线内部相邻点可走（walk 边），复刻真实数据的竖直绳。"""
    graph = build_graph(_rope_route())
    plan = graph.find_path(Coordinate.map_point(98, 11), Coordinate.map_point(98, 23))
    assert len(plan.nodes) == 13
    assert plan.distance == pytest.approx(12.0)
    assert all(step.action == "rope" for step in plan.steps)


def test_nearest_node_snaps_within_tolerance() -> None:
    """容差内的坐标吸附到最近节点，不报错。"""
    graph = build_graph(_synthetic_route())
    node = graph.nearest_node(Coordinate.map_point(0, 12))
    assert node.position == Coordinate.map_point(0, 10)


def test_nearest_node_rejects_beyond_tolerance() -> None:
    """超出容差必须报错，而不是悄悄吸附到一个很远的点。"""
    graph = build_graph(_synthetic_route())
    with pytest.raises(GraphError, match="超出吸附容差"):
        graph.nearest_node(Coordinate.map_point(0, 10 + DEFAULT_SNAP_TOLERANCE + 5))


def test_custom_snap_tolerance() -> None:
    """容差可显式放宽。"""
    graph = build_graph(_synthetic_route(), snap_tolerance=100)
    assert graph.snap_tolerance == 100
    assert graph.nearest_node(Coordinate.map_point(0, 60)).position == Coordinate.map_point(0, 10)


def test_snap_tolerance_validation() -> None:
    """容差非法必须报错。"""
    route = _synthetic_route()
    with pytest.raises(GraphError, match="snap_tolerance 必须是整数"):
        RouteGraph(route, snap_tolerance=1.5)  # type: ignore[arg-type]
    with pytest.raises(GraphError, match="不能为负"):
        RouteGraph(route, snap_tolerance=-1)
    with pytest.raises(GraphError, match="route 必须是 Route"):
        RouteGraph("not-a-route")  # type: ignore[arg-type]


def test_rejects_viewport_coordinates() -> None:
    """硬约束 3：图搜索只接受 map 坐标，viewport 坐标被显式拒绝。"""
    graph = build_graph(_synthetic_route())
    with pytest.raises(GraphError, match="必须是 map 坐标"):
        graph.find_path(Coordinate.viewport_point(0, 10), Coordinate.map_point(4, 10))
    with pytest.raises(GraphError, match="必须是 map 坐标"):
        graph.nearest_node(Coordinate.viewport_point(0, 10))
    with pytest.raises(GraphError, match="必须是 Coordinate"):
        graph.find_path((0, 10), Coordinate.map_point(4, 10))  # type: ignore[arg-type]


def test_disconnected_paths_raise() -> None:
    """两条互不相连的路线之间必须报不可达。"""
    route = Route(
        map_name="disconnected",
        source="<test>",
        paths=(
            _line_path(0, 5, 10, index=0),
            _line_path(0, 5, 30, index=1),
        ),
    )
    graph = build_graph(route)
    with pytest.raises(GraphError, match="不可达"):
        graph.find_path(Coordinate.map_point(0, 10), Coordinate.map_point(0, 30))


def test_empty_route_rejected() -> None:
    """没有路点的路线无法建图。"""
    with pytest.raises(RouteError):
        Route(map_name="empty", source="<test>", paths=())


def test_graph_str_is_readable() -> None:
    graph = build_graph(_synthetic_route())
    text = str(graph)
    assert "RouteGraph" in text
    assert "synthetic" in text


# ------------------------------------------------------------- 真实地图


@needs_map
def test_real_map_graph_shape() -> None:
    """真实地图建图：234 节点，walk 454 边，jump 144 边。"""
    route = load_route(MAP_PATH)
    graph = build_graph(route)
    assert len(graph.nodes) == 234
    walk = [edge for edge in graph.edges if edge.kind == EDGE_WALK]
    jump = [edge for edge in graph.edges if edge.kind == EDGE_JUMP]
    assert len(walk) == 454
    assert len(jump) == 144


@needs_map
def test_real_map_each_path_traversable() -> None:
    """每条路线自身首尾都可达。"""
    route = load_route(MAP_PATH)
    graph = build_graph(route)
    for path in route.paths:
        plan = graph.find_path(path.start.position, path.end.position)
        assert plan.destination == path.end.position
        assert plan.distance > 0


@needs_map
def test_real_map_cross_layer_path_uses_jumpups() -> None:
    """从最底层跑到最上层，路径必须包含 jumpup 路点。"""
    route = load_route(MAP_PATH)
    graph = build_graph(route)
    plan = graph.find_path(Coordinate.map_point(43, 59), Coordinate.map_point(65, 11))
    jumpups = [step for step in plan.steps if step.action == "jumpup"]
    assert len(jumpups) >= 3
    assert plan.snapped_goal == Coordinate.map_point(65, 11)
    assert plan.distance > 0


@needs_map
def test_real_map_reproducible() -> None:
    """同一输入两次寻路结果必须完全一致（无隐藏状态）。"""
    route = load_route(MAP_PATH)
    graph = build_graph(route)
    start, goal = Coordinate.map_point(43, 59), Coordinate.map_point(102, 45)
    first = graph.find_path(start, goal)
    second = graph.find_path(start, goal)
    assert first.waypoints == second.waypoints
    assert first.distance == second.distance
