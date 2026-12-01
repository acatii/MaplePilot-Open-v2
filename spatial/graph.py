"""spatial/graph.py：路线图与基础图搜索。

.. deprecated:: 2026-11-29
   **本模块已废弃，不要在新代码里使用。**

   废弃原因：它的核心假设是"我们没有地图数据，只能靠视觉拼接 + 路线点串图"。
   参考数据源客户端解包成功后，`foothold` 数据**自带 `prev`/`next` 连接关系**，
   拓扑是数据自带的，不需要任何视觉推断。

   替代方案：
   - 数据源：`spatial/beidou_map.py`（参考数据源 MapData 加载器）
   - 拓扑图：直接用 foothold 的 prev/next 建图（阶段 4 实现）

   为什么暂时保留：`path_latch.py`、`loop/route_runner.py`、`scripts/` 和
   多个测试仍引用本模块的 `PathPlan` / `GraphNode` / `RouteGraph`。
   阶段 4 完成拓扑替换后，本模块连同引用一起删除。

   实测证据（2026-11-29）：参考数据源与 maps_json 的 1110 段平台逐个 id、
   逐个坐标字段比对，**0 处不同**；坐标系无需任何翻转。

---

把 Route 的路线点串成一张可搜索的图：

- **同一条路线内相邻的点**：双向边，权重 = 欧氏距离。
  这是地图里真正的可行走结构（平台是一串横排点，绳子是一串竖排点）。
- **jumpup 点的 rope_top**：从平台跳到该坐标上的节点，即平台与绳子的连接。
  实测 36 个 jumpup 全部带 rope_top，且目标坐标正好是该绳子路线的起点。

搜索用 Dijkstra，而不是"坐标最近的点一路贪心串联"：
贪心串联在两条平行平台之间会跳线，而 Dijkstra 权重非负、带跳转边，
能保证拿到真正的最短路径，且不可达时明确报错而不是给出错误的路径。

MVP 只支持单张非滚轴地图；不做多地图、不做换线。
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import Final

from .coordinate import Coordinate
from .route import Route, RouteStep

LOGGER = logging.getLogger(__name__)

#: 边类型：沿路线相邻点行走。
EDGE_WALK: Final[str] = "walk"
#: 边类型：jumpup 跳到 rope_top（平台 <-> 绳子）。
EDGE_JUMP: Final[str] = "jump"

#: 起点/终点吸附到最近路线点的最大距离（地图单位）。
#: 超过该距离说明角色不在任何路线上，宁可报错也不硬猜。
DEFAULT_SNAP_TOLERANCE: Final[int] = 20


class GraphError(RuntimeError):
    """图搜索失败：坐标非法、超出吸附范围、或两点不可达。"""


@dataclass(frozen=True, slots=True)
class GraphNode:
    """路线图中的一个节点（对应一个 RouteStep）。"""

    index: int
    path_index: int
    step_index: int
    step: RouteStep

    @property
    def position(self) -> Coordinate:
        """节点在地图坐标系中的位置。"""
        return self.step.position

    @property
    def action(self) -> str:
        """节点对应的动作。"""
        return self.step.action


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """图中的一条有向边。"""

    source: int
    target: int
    weight: float
    kind: str


@dataclass(frozen=True, slots=True)
class PathPlan:
    """一次寻路的结果。"""

    nodes: tuple[GraphNode, ...]
    distance: float
    start: Coordinate
    goal: Coordinate
    snapped_start: Coordinate
    snapped_goal: Coordinate

    @property
    def waypoints(self) -> tuple[Coordinate, ...]:
        """途经点序列（地图坐标）。"""
        return tuple(node.position for node in self.nodes)

    @property
    def steps(self) -> tuple[RouteStep, ...]:
        """途经点对应的 RouteStep 序列。"""
        return tuple(node.step for node in self.nodes)

    @property
    def destination(self) -> Coordinate:
        """最终目标点（已吸附到路线上的点）。"""
        return self.nodes[-1].position

    def __str__(self) -> str:
        return (
            f"PathPlan(nodes={len(self.nodes)}, distance={self.distance:.1f}, "
            f"start={self.snapped_start}, goal={self.snapped_goal})"
        )


def _require_map_coordinate(coordinate: object, *, where: str) -> Coordinate:
    """校验入参是 map 坐标（硬约束 3）。"""
    if not isinstance(coordinate, Coordinate):
        raise GraphError(f"{where} 必须是 Coordinate，实际：{type(coordinate).__name__}")
    if not coordinate.is_map:
        raise GraphError(f"{where} 必须是 map 坐标，实际：{coordinate.system}")
    return coordinate


def _build_nodes(route: Route) -> tuple[GraphNode, ...]:
    """把 Route 的每个路点变成图节点（顺序：先路线、后点序）。"""
    nodes: list[GraphNode] = []
    index = 0
    for path in route.paths:
        for step_index, step in enumerate(path.steps):
            nodes.append(
                GraphNode(index=index, path_index=path.index, step_index=step_index, step=step)
            )
            index += 1
    return tuple(nodes)


def _walk_edges(nodes: tuple[GraphNode, ...]) -> list[GraphEdge]:
    """同一条路线内相邻点的双向边。"""
    edges: list[GraphEdge] = []
    previous: GraphNode | None = None
    for node in nodes:
        if previous is not None and previous.path_index == node.path_index:
            weight = previous.position.distance_to(node.position)
            edges.append(GraphEdge(previous.index, node.index, weight, EDGE_WALK))
            edges.append(GraphEdge(node.index, previous.index, weight, EDGE_WALK))
        previous = node
    return edges


def _jump_edges(nodes: tuple[GraphNode, ...]) -> list[GraphEdge]:
    """jumpup -> rope_top 的双向跳转边（平台与绳子之间的连接）。

    双向是有意的：向上是抓绳（jumpup），向下是从绳子落到平台。
    MVP 的跑图探针需要能原路返回，因此两个方向都建边。
    """
    by_position: dict[tuple[int, int], list[GraphNode]] = {}
    for node in nodes:
        by_position.setdefault(node.position.as_tuple(), []).append(node)

    edges: list[GraphEdge] = []
    for node in nodes:
        rope_top = node.step.rope_top
        if rope_top is None:
            continue
        weight = node.position.distance_to(rope_top)
        for target in by_position.get(rope_top.as_tuple(), ()):
            if target.index == node.index:
                continue
            edges.append(GraphEdge(node.index, target.index, weight, EDGE_JUMP))
            edges.append(GraphEdge(target.index, node.index, weight, EDGE_JUMP))
    return edges


class RouteGraph:
    """路线图：把 Route 建成可搜索的图，并做 Dijkstra 最短路径。"""

    def __init__(self, route: Route, *, snap_tolerance: int = DEFAULT_SNAP_TOLERANCE) -> None:
        if not isinstance(route, Route):
            raise GraphError(f"route 必须是 Route，实际：{type(route).__name__}")
        if not isinstance(snap_tolerance, int) or isinstance(snap_tolerance, bool):
            raise GraphError(f"snap_tolerance 必须是整数，实际：{snap_tolerance!r}")
        if snap_tolerance < 0:
            raise GraphError(f"snap_tolerance 不能为负：{snap_tolerance}")

        self._route = route
        self._snap_tolerance = snap_tolerance
        self._nodes = _build_nodes(route)
        if not self._nodes:
            raise GraphError("路线不含任何节点，无法建图")

        edges = _walk_edges(self._nodes) + _jump_edges(self._nodes)
        adjacency: dict[int, list[GraphEdge]] = {}
        for edge in edges:
            adjacency.setdefault(edge.source, []).append(edge)
        self._edges = tuple(edges)
        self._adjacency = adjacency

        LOGGER.info(
            "路线图已建立：nodes=%d edges=%d（walk=%d, jump=%d）",
            len(self._nodes),
            len(self._edges),
            sum(1 for e in self._edges if e.kind == EDGE_WALK),
            sum(1 for e in self._edges if e.kind == EDGE_JUMP),
        )

    @property
    def route(self) -> Route:
        """建图所用的路线。"""
        return self._route

    @property
    def nodes(self) -> tuple[GraphNode, ...]:
        """全部节点。"""
        return self._nodes

    @property
    def edges(self) -> tuple[GraphEdge, ...]:
        """全部有向边。"""
        return self._edges

    @property
    def snap_tolerance(self) -> int:
        """吸附容差（地图单位）。"""
        return self._snap_tolerance

    def nearest_node(self, coordinate: Coordinate) -> GraphNode:
        """返回离给定 map 坐标最近的节点；超出容差则报错。"""
        target = _require_map_coordinate(coordinate, where="nearest_node")
        best = min(self._nodes, key=lambda node: node.position.distance_to(target))
        distance = best.position.distance_to(target)
        if distance > self._snap_tolerance:
            raise GraphError(
                f"坐标 {target} 距最近路线点 {best.position} 有 {distance:.1f}，"
                f"超出吸附容差 {self._snap_tolerance}；角色可能不在已知路线上"
            )
        return best

    def _dijkstra(self, source: int, target: int) -> tuple[list[int], float]:
        """Dijkstra：返回 (节点索引序列, 总距离)。"""
        distances: dict[int, float] = {source: 0.0}
        previous: dict[int, int] = {}
        heap: list[tuple[float, int]] = [(0.0, source)]
        settled: set[int] = set()

        while heap:
            cost, current = heapq.heappop(heap)
            if current in settled:
                continue
            settled.add(current)
            if current == target:
                break
            for edge in self._adjacency.get(current, ()):
                if edge.target in settled:
                    continue
                candidate = cost + edge.weight
                if candidate < distances.get(edge.target, math.inf):
                    distances[edge.target] = candidate
                    previous[edge.target] = current
                    heapq.heappush(heap, (candidate, edge.target))

        if target not in distances:
            raise GraphError("起点与终点在路线图中不可达")

        order: list[int] = [target]
        while order[-1] != source:
            order.append(previous[order[-1]])
        order.reverse()
        return order, distances[target]

    def find_path(self, start: Coordinate, goal: Coordinate) -> PathPlan:
        """在地图上从 start 走到 goal 的最短路径。"""
        start_coordinate = _require_map_coordinate(start, where="find_path.start")
        goal_coordinate = _require_map_coordinate(goal, where="find_path.goal")
        source_node = self.nearest_node(start_coordinate)
        target_node = self.nearest_node(goal_coordinate)
        order, distance = self._dijkstra(source_node.index, target_node.index)
        return PathPlan(
            nodes=tuple(self._nodes[index] for index in order),
            distance=distance,
            start=start_coordinate,
            goal=goal_coordinate,
            snapped_start=source_node.position,
            snapped_goal=target_node.position,
        )

    def __str__(self) -> str:
        return (
            f"RouteGraph(map={self._route.map_name}, nodes={len(self._nodes)}, "
            f"edges={len(self._edges)})"
        )


def build_graph(route: Route, *, snap_tolerance: int = DEFAULT_SNAP_TOLERANCE) -> RouteGraph:
    """便捷构造函数。"""
    return RouteGraph(route, snap_tolerance=snap_tolerance)
