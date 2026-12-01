"""loop/route_runner.py：旧版**开环**跑图主循环（阶段 4 第二部分，历史对照）。

⚠️ 本文件已不是主入口。主入口是 loop/runner.py（闭环：每次按键后重新截图验证）。
保留原因：作为开环查表的对照样本，并供 scripts/run_route_probe.py 探针使用。

串联 capture -> perception -> spatial -> decision -> input：

    截图 -> 模板匹配定位角色 -> 换算 map 坐标 -> 判断是否到达
    -> 计算方向键 -> SafetyValidator 校验 -> 按下/松开 -> 再次截图

**安全限制（本阶段硬性要求，代码内不可绕过）**
- 循环最多「MAX_ITERATIONS」= 5 次；
- 每次按键按住不超过「MAX_KEY_HOLD_SECONDS」= 0.2 秒；
- SafetyValidator 的 kill switch 已挂载：触发后立即停止，不再产生任何输入。
  上限只能调小不能调大（RunnerLimits 会拒绝超过硬上限的配置）。

**低置信度绝不触发输入**（硬约束 5）：定位失败或置信度低于阈值时，
循环以失败结束，不会按下任何键。

**本阶段不做打怪**：没有攻击、血蓝监控、死亡检测、回城。
这些属于阶段 4 的后续部分，本轮任务明确排除。

**角色模板必须由调用方提供**：data/legacy/ 里只有怪物模板，没有角色模板，
所以本模块不内置任何模板路径，也不猜测角色外观。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from behavior.input_humanizer import InputHumanizer
from capture.provider import CaptureProvider, Frame
from decision.strategy import Decision, RouteStrategy
from input.backend import InputBackend, InputBackendError
from perception.template import Detection, Template, TemplateMatcher, TemplateMatchError
from safety.validator import (
    ACTION_PRESS,
    ACTION_RELEASE,
    InputAction,
    SafetyValidator,
    SafetyViolation,
)
from spatial.coordinate import Coordinate
from spatial.graph import GraphError, PathPlan, RouteGraph
from spatial.map_view import MapViewport

LOGGER = logging.getLogger(__name__)

#: 硬上限：循环最多执行次数。
MAX_ITERATIONS: Final[int] = 5
#: 硬上限：单次按键最长按住秒数。
MAX_KEY_HOLD_SECONDS: Final[float] = 0.2
#: 未注入 humanizer 时的默认按住时长（远小于硬上限）。
DEFAULT_KEY_HOLD_SECONDS: Final[float] = 0.06
#: 定位默认最低置信度（低于它视为定位失败）。
DEFAULT_LOCATE_CONFIDENCE: Final[float] = 0.8

#: 停止原因（写入结果与日志，便于验收追溯）。
STOP_ARRIVED: Final[str] = "已到达目标"
STOP_MAX_ITERATIONS: Final[str] = "已达最大循环次数"
STOP_KILL_SWITCH: Final[str] = "kill switch 已触发"
STOP_LOCATE_FAILED: Final[str] = "角色定位失败"
STOP_INPUT_FAILED: Final[str] = "输入被拒绝或注入失败"
STOP_PLAN_FAILED: Final[str] = "寻路失败"


class RunnerError(RuntimeError):
    """循环配置或调用方式非法。"""


class LocateError(RuntimeError):
    """定位失败：帧内没有可信的角色位置。"""


@dataclass(frozen=True, slots=True)
class RunnerLimits:
    """循环安全上限。只能调小，不能超过硬上限。"""

    max_iterations: int = MAX_ITERATIONS
    max_key_hold_seconds: float = MAX_KEY_HOLD_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            raise RunnerError(f"max_iterations 必须是整数，实际：{self.max_iterations!r}")
        if not 1 <= self.max_iterations <= MAX_ITERATIONS:
            raise RunnerError(
                f"max_iterations 必须落在 [1, {MAX_ITERATIONS}]，实际：{self.max_iterations}"
            )
        if isinstance(self.max_key_hold_seconds, bool) or not isinstance(
            self.max_key_hold_seconds, (int, float)
        ):
            raise RunnerError(
                f"max_key_hold_seconds 必须是数值，实际：{self.max_key_hold_seconds!r}"
            )
        if not 0.0 < float(self.max_key_hold_seconds) <= MAX_KEY_HOLD_SECONDS:
            raise RunnerError(
                f"max_key_hold_seconds 必须落在 (0, {MAX_KEY_HOLD_SECONDS}]，"
                f"实际：{self.max_key_hold_seconds}"
            )


@dataclass(frozen=True, slots=True)
class Located:
    """一次定位结果：视口坐标 + 地图坐标 + 置信度 + 来源。"""

    viewport: Coordinate
    map_point: Coordinate
    confidence: float
    source: str
    bbox_left: int
    bbox_top: int

    def __post_init__(self) -> None:
        if not self.viewport.is_viewport:
            raise RunnerError(f"viewport 必须是 viewport 坐标，实际：{self.viewport.system}")
        if not self.map_point.is_map:
            raise RunnerError(f"map_point 必须是 map 坐标，实际：{self.map_point.system}")
        if not 0.0 <= self.confidence <= 1.0:
            raise RunnerError(f"confidence 必须落在 [0, 1]，实际：{self.confidence}")
        if not self.source:
            raise RunnerError("source 不能为空：验收门要求日志含来源")

    def __str__(self) -> str:
        return (
            f"Located(viewport={self.viewport}, map={self.map_point}, "
            f"confidence={self.confidence:.3f}, source={self.source!r})"
        )


class CharacterLocator:
    """用模板匹配在截图中定位角色，并把视口像素换算成地图坐标。"""

    def __init__(
        self,
        template: Template,
        *,
        viewport: MapViewport | None = None,
        matcher: TemplateMatcher | None = None,
        min_confidence: float = DEFAULT_LOCATE_CONFIDENCE,
    ) -> None:
        if not isinstance(template, Template):
            raise RunnerError(f"template 必须是 Template，实际：{type(template).__name__}")
        if not 0.0 <= min_confidence <= 1.0:
            raise RunnerError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        self._template = template
        self._viewport = MapViewport.static() if viewport is None else viewport
        self._matcher = (
            TemplateMatcher(min_confidence=min_confidence) if matcher is None else matcher
        )
        self._min_confidence = float(min_confidence)

    @property
    def template(self) -> Template:
        """用于定位的模板。"""
        return self._template

    @property
    def viewport(self) -> MapViewport:
        """视口换算配置。"""
        return self._viewport

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    def locate(self, frame: Frame) -> Located:
        """定位角色；无命中或置信度不足时抛 LocateError（绝不返回猜测值）。"""
        try:
            detections = self._matcher.match(frame, self._template)
        except TemplateMatchError as exc:
            raise LocateError(f"模板匹配失败：{exc}") from exc
        if not detections:
            raise LocateError(f"帧内未找到角色模板 {self._template.name!r}")
        best = max(detections, key=lambda item: float(item.confidence or 0.0))
        if float(best.confidence or 0.0) < self._min_confidence:
            raise LocateError(
                f"最高置信度 {best.confidence} 低于阈值 {self._min_confidence}，拒绝定位"
            )
        return self._to_located(best)

    def _to_located(self, detection: Detection) -> Located:
        bbox = detection.bbox
        center_x = int(bbox.left) + int(bbox.width) // 2
        center_y = int(bbox.top) + int(bbox.height) // 2
        viewport_point = Coordinate.viewport_point(center_x, center_y)
        return Located(
            viewport=viewport_point,
            map_point=self._viewport.viewport_to_map(viewport_point),
            confidence=min(max(float(detection.confidence or 0.0), 0.0), 1.0),
            source=str(detection.source),
            bbox_left=int(bbox.left),
            bbox_top=int(bbox.top),
        )

    def __str__(self) -> str:
        return f"CharacterLocator(template={self._template.name!r}, viewport={self._viewport})"


@dataclass(frozen=True, slots=True)
class IterationRecord:
    """单次循环的完整记录（验收门要求含 confidence / source / 决策理由）。"""

    index: int
    located: Located
    key: str
    reason: str
    distance: float
    hold_seconds: float
    next_waypoint: Coordinate | None

    def __str__(self) -> str:
        return (
            f"#{self.index} map={self.located.map_point} "
            f"confidence={self.located.confidence:.3f} source={self.located.source!r} "
            f"key={self.key!r} hold={self.hold_seconds:.3f}s "
            f"distance={self.distance:.1f} reason={self.reason!r}"
        )


@dataclass(frozen=True, slots=True)
class RunResult:
    """一次跑图的完整结果。"""

    arrived: bool
    stop_reason: str
    iterations: int
    trace: tuple[IterationRecord, ...]
    plan: PathPlan | None = None

    def __str__(self) -> str:
        return (
            f"RunResult(arrived={self.arrived}, stop_reason={self.stop_reason!r}, "
            f"iterations={self.iterations})"
        )


class RouteRunner:
    """微缩版跑图主循环。"""

    def __init__(
        self,
        *,
        capture: CaptureProvider,
        locator: CharacterLocator,
        backend: InputBackend,
        validator: SafetyValidator,
        strategy: RouteStrategy,
        humanizer: InputHumanizer | None = None,
        limits: RunnerLimits | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(locator, CharacterLocator):
            raise RunnerError(f"locator 必须是 CharacterLocator，实际：{type(locator).__name__}")
        if not isinstance(strategy, RouteStrategy):
            raise RunnerError(f"strategy 必须是 RouteStrategy，实际：{type(strategy).__name__}")
        if not isinstance(validator, SafetyValidator):
            raise RunnerError(f"validator 必须是 SafetyValidator，实际：{type(validator).__name__}")
        self._capture = capture
        self._locator = locator
        self._backend = backend
        self._validator = validator
        self._strategy = strategy
        self._humanizer = humanizer
        self._limits = RunnerLimits() if limits is None else limits
        self._sleep = sleep

    @property
    def limits(self) -> RunnerLimits:
        """当前生效的安全上限。"""
        return self._limits

    @property
    def locator(self) -> CharacterLocator:
        """定位器。"""
        return self._locator

    def run(self, goal: Coordinate, *, graph: RouteGraph | None = None) -> RunResult:
        """从当前位置跑向 goal；最多 MAX_ITERATIONS 次。"""
        if not isinstance(goal, Coordinate):
            raise RunnerError(f"goal 必须是 Coordinate，实际：{type(goal).__name__}")
        if not goal.is_map:
            raise RunnerError(f"goal 必须是 map 坐标，实际：{goal.system}")

        trace: list[IterationRecord] = []
        plan: PathPlan | None = None

        for index in range(1, self._limits.max_iterations + 1):
            if self._validator.kill_switch_engaged:
                return self._stop(False, STOP_KILL_SWITCH, trace, plan)
            try:
                frame = self._capture.grab()
                located = self._locator.locate(frame)
            except LocateError as exc:
                LOGGER.warning("第 %d 次循环定位失败：%s", index, exc)
                return self._stop(False, f"{STOP_LOCATE_FAILED}：{exc}", trace, plan)
            except Exception as exc:  # noqa: BLE001 - 截图失败也必须安全停止
                LOGGER.warning("第 %d 次循环截图失败：%s", index, exc)
                return self._stop(False, f"{STOP_LOCATE_FAILED}：{exc}", trace, plan)

            if plan is None and graph is not None:
                try:
                    plan = graph.find_path(located.map_point, goal)
                except GraphError as exc:
                    LOGGER.warning("寻路失败：%s", exc)
                    return self._stop(False, f"{STOP_PLAN_FAILED}：{exc}", trace, plan)

            decision = self._decide(located.map_point, goal, plan)
            if decision.arrived:
                LOGGER.info(
                    "第 %d 次循环已到达：map=%s confidence=%.3f source=%s reason=%s",
                    index,
                    located.map_point,
                    located.confidence,
                    located.source,
                    decision.reason,
                )
                return self._stop(True, STOP_ARRIVED, trace, plan, iterations=len(trace))

            try:
                record = self._press(index, located, decision, plan)
            except (SafetyViolation, InputBackendError) as exc:
                # kill switch 若在按键过程中触发，后端会立即 stop，
                # 随之而来的 release 失败是**结果**而不是原因：如实报 kill switch。
                if self._validator.kill_switch_engaged:
                    LOGGER.warning("第 %d 次循环按键过程中 kill switch 触发：%s", index, exc)
                    return self._stop(False, STOP_KILL_SWITCH, trace, plan)
                LOGGER.warning("第 %d 次循环输入被拒绝：%s", index, exc)
                return self._stop(False, f"{STOP_INPUT_FAILED}：{exc}", trace, plan)
            trace.append(record)
            LOGGER.info("循环记录：%s", record)

        return self._stop(False, STOP_MAX_ITERATIONS, trace, plan)

    def _decide(
        self, current: Coordinate, goal: Coordinate, plan: PathPlan | None
    ) -> Decision:
        """有路径规划时朝下一个途经点走，否则直接朝目标走。"""
        if plan is None:
            return self._strategy.decide(current, goal)
        return self._strategy.decide_toward_plan(current, plan)

    def _press(
        self, index: int, located: Located, decision: Decision, plan: PathPlan | None
    ) -> IterationRecord:
        """校验并执行一次方向键按住-松开，返回循环记录。"""
        key = decision.key
        if key is None:
            raise RunnerError("arrived 的决策不应走到 _press")
        hold = self._hold_seconds(key)
        next_waypoint = (
            self._strategy.next_waypoint(located.map_point, plan) if plan is not None else None
        )

        self._validator.enforce(InputAction(kind=ACTION_PRESS, key=key))
        try:
            self._backend.press(key)
            self._sleep(hold)
        finally:
            self._backend.release(key)
        self._validator.enforce(InputAction(kind=ACTION_RELEASE, key=key))

        return IterationRecord(
            index=index,
            located=located,
            key=key,
            reason=decision.reason,
            distance=decision.distance,
            hold_seconds=hold,
            next_waypoint=next_waypoint,
        )

    def _hold_seconds(self, key: str) -> float:
        """按住时长：humanizer 给出的时长，但绝不超过硬上限。"""
        if self._humanizer is None:
            planned = DEFAULT_KEY_HOLD_SECONDS
        else:
            planned = float(self._humanizer.key_hold_duration(key))
        return min(max(planned, 0.0), self._limits.max_key_hold_seconds)

    def _stop(
        self,
        arrived: bool,
        reason: str,
        trace: list[IterationRecord],
        plan: PathPlan | None,
        *,
        iterations: int | None = None,
    ) -> RunResult:
        count = len(trace) if iterations is None else iterations
        LOGGER.info("循环结束：arrived=%s reason=%s iterations=%d", arrived, reason, count)
        return RunResult(
            arrived=arrived,
            stop_reason=reason,
            iterations=count,
            trace=tuple(trace),
            plan=plan,
        )

    def __str__(self) -> str:
        return f"RouteRunner(limits={self._limits}, locator={self._locator})"
