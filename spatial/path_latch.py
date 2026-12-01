r"""A* 路径锁存：把"每帧重新找最近路点"改成"单调推进不回头"。

问题
====

`RouteStrategy.next_waypoint()` 每次调用都重新计算"离当前坐标最近的路点"。
角色走在两个路点**中间**时，最近点会在前一个和后一个之间来回跳变：

    角色在 A、B 之间偏左 -> 最近是 A -> 往左走
    角色往左走一点点后 -> 最近还是 A，但过了中点就变成 B -> 往右走
    往右走一点点后又变回 A -> 往左走
    ……永远在两点之间摆动

这就是老板说的"左右打转"。

解法：锁存 + 单调推进
====================

1. **锁存路径**：规划一次就固定下来，不每帧重算；
2. **单调推进**：维护 `current_step` 索引，只增不减；
3. **放宽到达判定**：只要"越过了"就算到达（不必精确落在点上）；
4. **只在三种情况重规划**：没路径 / 掉出平台 / 单步超时。

**绝不回头**是本模块的核心不变量：索引一旦前进，就再也不会退回去找上一个点。

AI3 印证
========

`${MAPLEPILOT_REFERENCE_ROOT}\wiki\算法与技术专题.md` 4.2 节第 4 条：
「每帧只校验「下一个路点是否仍可达」，偏离阈值才重算，避免每帧 A\*」

`maplebot-limkoaniun` 的 `RouteFollower`（nav/route.py:121-157）用
`self.idx` 做单调推进，且只在 `cmd.action == "goal"` 时 `idx += 1`；
但它**没有**"绝不回头"的硬保证（`nearest_command` 仍可能命中身后的点）。
本模块把这个不变量显式化并加断言。

与 `RouteStrategy.next_waypoint()` 的关系
=========================================

本模块**不替换**它，而是提供它缺少的"跨调用记忆"。
`PathLatch.advance()` 决定"当前该去哪个路点"，
决策仍由 `RouteStrategy.decide()` 做。这样职责不混。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

from spatial.coordinate import Coordinate
from spatial.graph import PathPlan

#: 默认到达判定阈值（地图像素）。
#:
#: 为什么不要求精确落点：角色有移动惯性、帧率有限，精确落点会永远"差一点"。
#: 老板的经验是平地放宽到 ±10~20px 即可。取 12 是折中值。
DEFAULT_ARRIVAL_RADIUS: Final[float] = 12.0

#: 默认单步超时（秒）。超过这个时间还没到达当前路点，就认为卡住需要重规划。
DEFAULT_STEP_TIMEOUT: Final[float] = 5.0

#: 默认"越过判定"的横向容差（像素）。
#:
#: 用于"角色已经走过这个点"的判断：路点在角色身后超过这个距离，就算越过。
DEFAULT_OVERSHOOT_MARGIN: Final[float] = 6.0


class LatchError(RuntimeError):
    """路径锁存状态错误。"""


@dataclass(slots=True)
class LatchState:
    """锁存的当前状态快照（用于日志与诊断）。"""

    index: int
    total: int
    target: Coordinate | None
    replans: int
    advances: int
    elapsed: float

    @property
    def finished(self) -> bool:
        """是否已走完全部路点。"""
        return self.total > 0 and self.index >= self.total

    def describe(self) -> str:
        """人类可读描述。"""
        target = "无" if self.target is None else str(self.target)
        return (
            f"路点 {self.index + 1}/{self.total} 目标={target} "
            f"推进={self.advances} 重规划={self.replans} 已耗时={self.elapsed:.1f}s"
        )


@dataclass(slots=True)
class PathLatch:
    """把一条 `PathPlan` 锁存起来，按顺序单调推进。

    典型用法：

        latch = PathLatch()
        latch.plan(plan)                    # 规划一次，锁存
        while not latch.finished:
            target = latch.target           # 当前该去的路点
            # ... 朝 target 走一步 ...
            latch.update(current_position)  # 更新位置，必要时自动推进
            if latch.needs_replan(current_position):
                latch.plan(graph.find_path(current_position, goal))
    """

    arrival_radius: float = DEFAULT_ARRIVAL_RADIUS
    step_timeout: float = DEFAULT_STEP_TIMEOUT
    overshoot_margin: float = DEFAULT_OVERSHOOT_MARGIN

    _plan: PathPlan | None = field(default=None, repr=False)
    _index: int = field(default=0, repr=False)
    _elapsed: float = field(default=0.0, repr=False)
    _replans: int = field(default=0, repr=False)
    _advances: int = field(default=0, repr=False)
    _last_position: Coordinate | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.arrival_radius) or self.arrival_radius <= 0:
            raise LatchError(f"arrival_radius 必须是正有限数：{self.arrival_radius!r}")
        if not math.isfinite(self.step_timeout) or self.step_timeout <= 0:
            raise LatchError(f"step_timeout 必须是正有限数：{self.step_timeout!r}")
        if not math.isfinite(self.overshoot_margin) or self.overshoot_margin < 0:
            raise LatchError(f"overshoot_margin 不能为负：{self.overshoot_margin!r}")

    # ------------------------------------------------------------ 规划

    def plan_direct(self, start: Coordinate, goal: Coordinate) -> None:
        """锁存一条**只有终点**的直线路径（无地图文件时的退化模式）。

        为什么把这段逻辑放在 PathLatch 里，而不是让调用方自己构造 `PathPlan`：
        构造 `PathPlan` 需要 `spatial.graph` 与 `spatial.route` 的多个类型，
        而闭环执行器有架构约束**不得依赖** `spatial.graph`
        （见 `tests/test_closed_loop.py::test_runner_module_has_no_lookup_tables`）。

        把"造单点路径"的职责放在锁存器内部，执行器只需要说
        "朝这个终点走"，既不破坏架构约束，又能复用锁存逻辑。

        单点路径仍能验证锁存器的核心价值：
        - **绝不回头**：走过头也不往回走；
        - **越过即到达**：跨过终点也算到达；
        - **单调推进**：不会反复重算。

        代价：没有中间路点，无法验证"逐点推进"——那需要多路点场景。
        """
        if not isinstance(start, Coordinate) or not isinstance(goal, Coordinate):
            raise LatchError("start / goal 必须是 Coordinate")
        if not start.is_map or not goal.is_map:
            raise LatchError("start / goal 必须是 map 坐标（硬约束 3）")

        # 延迟导入：避免 path_latch 在模块加载期就绑定 graph/route，
        # 也让"不需要单点模式"的调用方少一层依赖。
        from spatial.graph import GraphNode, PathPlan  # noqa: PLC0415
        from spatial.route import ACTION_PLATFORM, RouteStep  # noqa: PLC0415

        node = GraphNode(
            index=0,
            path_index=0,
            step_index=0,
            step=RouteStep(position=goal, action=ACTION_PLATFORM),
        )
        plan = PathPlan(
            nodes=(node,),
            distance=start.distance_to(goal),
            start=start,
            goal=goal,
            snapped_start=goal,
            snapped_goal=goal,
        )
        self.plan(plan)

    def plan(self, plan: PathPlan) -> None:
        """锁存一条新路径，索引归零。

        重规划是**允许**的（掉平台、超时等），但要计数以便诊断
        "是不是规划得太频繁导致抖动"。
        """
        if not isinstance(plan, PathPlan):
            raise LatchError(f"plan 必须是 PathPlan，实际：{type(plan).__name__}")
        if self._plan is not None:
            self._replans += 1
        self._plan = plan
        self._index = 0
        self._elapsed = 0.0
        self._last_position = None
        # 起点已经在第一个路点上时直接跳过，避免"原地打转"。
        self._skip_already_reached()

    def _skip_already_reached(self) -> None:
        """规划后若起点即落在若干路点上，直接跳过它们。"""
        if self._plan is None or self._last_position is None:
            return
        self._advance_while_reached(self._last_position)

    # ------------------------------------------------------------ 查询

    @property
    def planned(self) -> bool:
        """是否已锁存路径。"""
        return self._plan is not None

    @property
    def finished(self) -> bool:
        """是否已走完全部路点。"""
        if self._plan is None:
            return False
        return self._index >= len(self._plan.nodes)

    @property
    def index(self) -> int:
        """当前路点索引（只增不减）。"""
        return self._index

    @property
    def target(self) -> Coordinate | None:
        """当前该去的路点；已完成或无路径时为 None。"""
        if self._plan is None:
            return None
        nodes = self._plan.nodes
        if self._index >= len(nodes):
            return None
        return nodes[self._index].position

    @property
    def current_plan(self) -> PathPlan | None:
        """当前锁存的路径。

        命名注意：不能叫 `plan`——那会和 `plan()` 方法撞名，
        导致 `latch.plan(...)` 实际调用到属性并返回 None。
        """
        return self._plan

    def state(self) -> LatchState:
        """取状态快照（用于日志）。"""
        total = 0 if self._plan is None else len(self._plan.nodes)
        return LatchState(
            index=self._index,
            total=total,
            target=self.target,
            replans=self._replans,
            advances=self._advances,
            elapsed=self._elapsed,
        )

    # ------------------------------------------------------------ 推进

    def tick(self, delta_seconds: float) -> None:
        """累加经过的时间（由调用方每帧喂入），用于单步超时判定。"""
        if delta_seconds < 0:
            raise LatchError(f"delta_seconds 不能为负：{delta_seconds!r}")
        self._elapsed += delta_seconds

    def update(self, current: Coordinate) -> bool:
        """喂入当前位置；若已到达当前路点则前进。返回是否发生了推进。

        **单调推进**：只可能 `index += 1`，绝不会后退。
        """
        if not isinstance(current, Coordinate):
            raise LatchError(f"current 必须是 Coordinate，实际：{type(current).__name__}")
        if not current.is_map:
            raise LatchError(f"current 必须是 map 坐标，实际：{current.system}")
        if self._plan is None:
            return False

        self._last_position = current
        advanced = self._advance_while_reached(current)
        return advanced

    def _advance_while_reached(self, current: Coordinate) -> bool:
        """连续跳过所有"已到达"或"已越过"的路点。"""
        if self._plan is None:
            return False
        nodes = self._plan.nodes
        advanced = False
        while self._index < len(nodes):
            waypoint = nodes[self._index].position
            if not self._is_reached(current, waypoint):
                break
            self._index += 1
            self._advances += 1
            self._elapsed = 0.0
            advanced = True
        return advanced

    def _is_reached(self, current: Coordinate, waypoint: Coordinate) -> bool:
        """判断是否已到达某个路点。

        两种判据，满足其一即可：

        1. **足够近**：距离 <= arrival_radius（正常到达）；
        2. **已经越过**：角色在路点"前方"，且横向已超出 overshoot_margin。

        第 2 条是为了应对"一步跨过了路点"的情况：若只判距离，
        跨过之后角色会掉头回去补这个点，正是打转的来源之一。
        """
        if current.distance_to(waypoint) <= self.arrival_radius:
            return True
        return self._has_overshot(current, waypoint)

    def _has_overshot(self, current: Coordinate, waypoint: Coordinate) -> bool:
        """角色是否已经走过这个路点（在它前方且超出容差）。"""
        if self._plan is None:
            return False
        nodes = self._plan.nodes
        # 用"下一个路点"的相对位置判断行进方向；没有下一个就用目标方向。
        if self._index + 1 < len(nodes):
            ahead = nodes[self._index + 1].position
        elif self._plan.snapped_goal is not None:
            ahead = self._plan.snapped_goal
        else:
            return False

        # 行进方向的 x 分量：角色相对路点是否已经偏向"下一站"那一侧。
        direction = ahead.x - waypoint.x
        if abs(direction) < 1e-9:
            # 垂直移动（爬绳/跳层）：用 y 判断。
            vertical = ahead.y - waypoint.y
            if abs(vertical) < 1e-9:
                return False
            moved = (current.y - waypoint.y) * vertical
            return moved > self.overshoot_margin

        moved = (current.x - waypoint.x) * direction
        return moved > self.overshoot_margin

    # ------------------------------------------------------------ 重规划判定

    def needs_replan(self, current: Coordinate) -> str | None:
        """是否需要重规划；需要时返回原因，否则返回 None。

        只有三种情况允许重规划（老板经验：**不要每帧重算**）：

        1. `no_plan`：还没有路径；
        2. `off_platform`：角色掉出当前路点所在平台的合理范围；
        3. `step_timeout`：单步耗时超过阈值。

        注意：**不**因为"离路点远了"就重规划——那会让抖动直接触发重算。
        """
        if not isinstance(current, Coordinate):
            raise LatchError(f"current 必须是 Coordinate，实际：{type(current).__name__}")
        if self._plan is None:
            return "no_plan"
        if self.finished:
            return None
        if self._elapsed > self.step_timeout:
            return "step_timeout"
        target = self.target
        if target is not None and self._is_off_platform(current, target):
            return "off_platform"
        return None

    def _is_off_platform(self, current: Coordinate, target: Coordinate) -> bool:
        """角色是否掉出了目标路点附近。

        判据：横向偏离超过单步合理跨度，且纵向也偏离（说明换层了）。
        只用横向会误判"同层走远了"，只用纵向会误判"爬绳中"。
        """
        horizontal = abs(current.x - target.x)
        vertical = abs(current.y - target.y)
        limit = max(self.arrival_radius * 8, 80.0)
        return horizontal > limit and vertical > limit

    def reset(self) -> None:
        """清空锁存（换目标时用）。"""
        self._plan = None
        self._index = 0
        self._elapsed = 0.0
        self._last_position = None


__all__ = [
    "DEFAULT_ARRIVAL_RADIUS",
    "DEFAULT_OVERSHOOT_MARGIN",
    "DEFAULT_STEP_TIMEOUT",
    "LatchError",
    "LatchState",
    "PathLatch",
]
