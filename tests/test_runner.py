"""阶段 4 第二部分：loop/route_runner.py 开环跑图主循环测试（历史对照）。

测试策略：构造一个**模拟世界**——假输入后端在收到按键后按方向移动角色，
截图 Provider 每次 grab 都把角色模板画在新位置。于是循环真的"推演"坐标：
决策 -> 按键 -> 世界移动 -> 下一帧 -> 再决策。

覆盖验收点：
- 循环能把角色坐标推向目标并判定到达（arrived=True）；
- 安全上限：最多 5 次循环、单次按住 ≤ 0.2 秒（humanizer 给更长也会被夹紧）；
- kill switch 挂载：运行前触发则零输入；运行中触发则立即停止；
- 低置信度 / 定位失败绝不触发输入（硬约束 5）；
- 循环记录含 confidence / source / 决策理由（验收门）；
- 硬约束 3：goal 必须是 map 坐标；
- 不做打怪：runner 模块不含攻击逻辑。
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest

from behavior.input_humanizer import BehaviorProfile, InputHumanizer
from behavior.random_source import RandomSource
from capture.provider import CAPTURE_SOURCE_MOCK, CaptureProvider, DpiInfo, Frame, Roi, WindowInfo
from decision.strategy import KEY_RIGHT
from input.backend import InputBackend, InputInjectionError, ScreenBounds
from loop.route_runner import (
    DEFAULT_KEY_HOLD_SECONDS,
    MAX_ITERATIONS,
    MAX_KEY_HOLD_SECONDS,
    STOP_ARRIVED,
    STOP_INPUT_FAILED,
    STOP_KILL_SWITCH,
    STOP_LOCATE_FAILED,
    STOP_MAX_ITERATIONS,
    STOP_PLAN_FAILED,
    CharacterLocator,
    IterationRecord,
    Located,
    LocateError,
    RouteRunner,
    RunnerError,
    RunnerLimits,
    RunResult,
)
from perception.template import Template
from safety.validator import SafetyValidator
from spatial.coordinate import Coordinate
from spatial.graph import build_graph
from spatial.map_view import MapViewport
from spatial.route import Route, RoutePath, RouteStep

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
TEMPLATE_SIZE = 10
#: 每次按键角色移动的地图单位（测试世界用固定步长，无随机）。
WORLD_STEP = 3


def _character_template() -> Template:
    """构造一张高频纹理的角色模板（方差大，NCC 有判别力）。"""
    ys, xs = np.mgrid[0:TEMPLATE_SIZE, 0:TEMPLATE_SIZE]
    value = (xs * 41 + ys * 67 + xs * ys * 13) % 256
    base = value.astype(np.uint8)
    return Template.from_image("character", np.stack([base, base, base], axis=2))


class _World:
    """模拟游戏世界：角色位置随按键移动。"""

    def __init__(self, x: int, y: int, *, step: int = WORLD_STEP) -> None:
        self.x = x
        self.y = y
        self.step = step
        self.moves: list[tuple[str, int, int]] = []

    def advance(self, key: str) -> None:
        """按方向移动一步。"""
        if key == "right":
            self.x += self.step
        elif key == "left":
            self.x -= self.step
        elif key == "down":
            self.y += self.step
        elif key == "up":
            self.y -= self.step
        else:
            raise AssertionError(f"世界收到了非方向键：{key!r}")
        self.moves.append((key, self.x, self.y))


class _WorldCapture(CaptureProvider):
    """把角色模板画在模拟世界坐标处的截图 Provider。

    背景取常数灰度：窗口方差为 0，NCC 在背景处恒为 -1，
    因此只有角色真正所在的位置能拿到高分——测试不会被伪命中干扰。
    """

    name = CAPTURE_SOURCE_MOCK

    def __init__(
        self, world: _World, template: Template, *, with_character: bool = True
    ) -> None:
        self._world = world
        self._template = template
        self._with_character = with_character
        self.grabbed = 0

    def grab(self, roi: Roi | None = None) -> Frame:
        data = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 128, dtype=np.uint8)
        if self._with_character:
            patch = self._template.data.astype(np.uint8)
            left = int(self._world.x) - TEMPLATE_SIZE // 2
            top = int(self._world.y) - TEMPLATE_SIZE // 2
            data[top : top + TEMPLATE_SIZE, left : left + TEMPLATE_SIZE] = np.stack(
                [patch, patch, patch], axis=2
            )
        self.grabbed += 1
        return Frame(data=data, source=self.name, captured_at=0.0)

    def window_info(self) -> WindowInfo:
        return WindowInfo(
            title="YOUR_CLIENT_TITLE",
            hwnd=None,
            left=0,
            top=0,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            visible=True,
            source=self.name,
        )

    def dpi(self) -> DpiInfo:
        return DpiInfo(scale=1.0, dpi=96, aware=True, source=self.name)


class _RecordingBackend(InputBackend):
    """内存假后端：只记录调用，并在 release 时推动模拟世界。"""

    def __init__(
        self, world: _World | None = None, *, fail_press: bool = False
    ) -> None:
        super().__init__(ScreenBounds(width=FRAME_WIDTH, height=FRAME_HEIGHT))
        self.calls: list[tuple[str, object]] = []
        self.world = world
        self.fail_press = fail_press

    def press(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        if self.fail_press:
            raise InputInjectionError("假后端模拟注入失败")
        self.calls.append(("press", normalized))

    def release(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        self.calls.append(("release", normalized))
        if self.world is not None:
            self.world.advance(normalized)

    def move(self, x: int, y: int) -> None:
        self._assert_running()
        self.calls.append(("move", (x, y)))

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._assert_running()
        self.calls.append(("click", (x, y, button)))

    def stop(self) -> None:
        self._mark_stopped()
        self.calls.append(("stop", None))

    @property
    def presses(self) -> list[str]:
        return [str(value) for kind, value in self.calls if kind == "press"]


def _platform_route(y: int = 100, start: int = 95, end: int = 125) -> Route:
    """一条水平平台路线，用于测试带路径规划的循环。"""
    steps = tuple(
        RouteStep(position=Coordinate.map_point(x, y), action="platform")
        for x in range(start, end + 1)
    )
    return Route(
        map_name="runner-test",
        source="<test>",
        paths=(RoutePath(path_type="platform", steps=steps),),
    )


def _build_runner(
    *,
    world: _World | None = None,
    with_character: bool = True,
    backend: _RecordingBackend | None = None,
    humanizer: InputHumanizer | None = None,
    limits: RunnerLimits | None = None,
    validator: SafetyValidator | None = None,
    sleep=None,
    min_confidence: float = 0.8,
) -> tuple[RouteRunner, _RecordingBackend, _WorldCapture, SafetyValidator]:
    template = _character_template()
    world = _World(100, 100) if world is None else world
    capture = _WorldCapture(world, template, with_character=with_character)
    backend = _RecordingBackend(world) if backend is None else backend
    validator = SafetyValidator() if validator is None else validator
    validator.bind_backend(backend)
    locator = CharacterLocator(template, min_confidence=min_confidence)
    runner = RouteRunner(
        capture=capture,
        locator=locator,
        backend=backend,
        validator=validator,
        strategy=__import__("decision.strategy", fromlist=["RouteStrategy"]).make_strategy(),
        humanizer=humanizer,
        limits=limits,
        sleep=(lambda _s: None) if sleep is None else sleep,
    )
    return runner, backend, capture, validator


# ----------------------------------------------------------- 硬性数值


def test_hard_safety_limits_are_literal() -> None:
    """本轮任务要求的安全上限必须是代码里的硬常量。"""
    assert MAX_ITERATIONS == 5
    assert MAX_KEY_HOLD_SECONDS == 0.2


def test_limits_cannot_exceed_hard_caps() -> None:
    """上限只能调小不能调大。"""
    with pytest.raises(RunnerError, match="max_iterations"):
        RunnerLimits(max_iterations=6)
    with pytest.raises(RunnerError, match="max_iterations"):
        RunnerLimits(max_iterations=0)
    with pytest.raises(RunnerError, match="max_key_hold_seconds"):
        RunnerLimits(max_key_hold_seconds=0.3)
    with pytest.raises(RunnerError, match="max_key_hold_seconds"):
        RunnerLimits(max_key_hold_seconds=0.0)
    # 调小是允许的。
    assert RunnerLimits(max_iterations=3, max_key_hold_seconds=0.1).max_iterations == 3


# ----------------------------------------------------------- 定位


def test_locator_finds_character_and_maps_coordinates() -> None:
    """定位器给出视口坐标 + map 坐标 + 置信度 + 来源。"""
    template = _character_template()
    world = _World(100, 100)
    capture = _WorldCapture(world, template)
    locator = CharacterLocator(template)
    located = locator.locate(capture.grab())
    assert isinstance(located, Located)
    assert located.viewport == Coordinate.viewport_point(100, 100)
    assert located.map_point == Coordinate.map_point(100, 100)
    assert located.confidence >= 0.8
    assert located.source == "template"


def test_locator_applies_viewport_scale() -> None:
    """视口像素经 scale 换算成地图单位（1 地图单位 = 2 像素）。"""
    template = _character_template()
    world = _World(200, 160)
    capture = _WorldCapture(world, template)
    locator = CharacterLocator(template, viewport=MapViewport.static(scale_x=2, scale_y=2))
    located = locator.locate(capture.grab())
    assert located.viewport == Coordinate.viewport_point(200, 160)
    assert located.map_point == Coordinate.map_point(100, 80)


def test_locator_raises_when_no_match() -> None:
    """帧内没有角色时抛 LocateError，绝不返回猜测坐标。"""
    template = _character_template()
    world = _World(100, 100)
    capture = _WorldCapture(world, template, with_character=False)
    with pytest.raises(LocateError, match="未找到角色模板"):
        CharacterLocator(template).locate(capture.grab())


def test_locator_rejects_bad_template() -> None:
    with pytest.raises(RunnerError, match="template 必须是 Template"):
        CharacterLocator("not-a-template")  # type: ignore[arg-type]
    with pytest.raises(RunnerError, match="min_confidence"):
        CharacterLocator(_character_template(), min_confidence=1.5)


# ----------------------------------------------------------- 主循环


def test_loop_moves_character_to_goal() -> None:
    """核心验收点：循环把角色坐标推到目标并判定到达。"""
    runner, backend, capture, _ = _build_runner()
    goal = Coordinate.map_point(112, 100)
    result = runner.run(goal)
    assert isinstance(result, RunResult)
    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED
    assert result.iterations == 4
    assert backend.presses == [KEY_RIGHT] * 4
    assert capture.grabbed == 5
    # 循环结束后角色确实到了目标（由模拟世界推演验证）。
    assert result.trace[-1].located.map_point == Coordinate.map_point(109, 100)


def test_loop_records_carry_confidence_source_reason() -> None:
    """验收门：循环日志必须含 confidence / source / 决策理由。"""
    runner, _, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(112, 100))
    for record in result.trace:
        assert isinstance(record, IterationRecord)
        assert 0.0 <= record.located.confidence <= 1.0
        assert record.located.source == "template"
        assert record.reason
        assert record.key in {"left", "right", "up", "down"}
        text = str(record)
        assert "confidence=" in text
        assert "source=" in text
        assert "reason=" in text


def test_loop_stops_at_max_iterations() -> None:
    """目标太远时，循环在第 5 次后停止，不会无限跑。"""
    runner, backend, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(200, 100))
    assert not result.arrived
    assert result.stop_reason == STOP_MAX_ITERATIONS
    assert result.iterations == MAX_ITERATIONS == 5
    assert len(backend.presses) == 5


def test_loop_respects_smaller_iteration_limit() -> None:
    """上限可调小：2 次后停止。"""
    runner, backend, _, _ = _build_runner(limits=RunnerLimits(max_iterations=2))
    result = runner.run(Coordinate.map_point(200, 100))
    assert result.iterations == 2
    assert len(backend.presses) == 2


def test_key_hold_never_exceeds_cap() -> None:
    """humanizer 给出 0.6 秒的按住时长，循环必须夹紧到 0.2 秒。"""
    profile = BehaviorProfile(key_hold_base=0.6, key_hold_sigma=0.0)
    humanizer = InputHumanizer(profile=profile, random_source=RandomSource(enabled=False))
    assert humanizer.key_hold_duration(KEY_RIGHT) >= 0.5
    sleeps: list[float] = []
    runner, _, _, _ = _build_runner(humanizer=humanizer, sleep=sleeps.append)
    result = runner.run(Coordinate.map_point(112, 100))
    assert sleeps, "循环必须真的按住按键一小段时间"
    assert all(value <= MAX_KEY_HOLD_SECONDS for value in sleeps)
    assert all(record.hold_seconds <= MAX_KEY_HOLD_SECONDS for record in result.trace)
    assert max(record.hold_seconds for record in result.trace) == pytest.approx(0.2)


def test_default_hold_is_below_cap() -> None:
    """未注入 humanizer 时使用保守默认值，仍不超过上限。"""
    sleeps: list[float] = []
    runner, _, _, _ = _build_runner(sleep=sleeps.append)
    runner.run(Coordinate.map_point(112, 100))
    assert all(value == pytest.approx(DEFAULT_KEY_HOLD_SECONDS) for value in sleeps)
    assert DEFAULT_KEY_HOLD_SECONDS <= MAX_KEY_HOLD_SECONDS


# ----------------------------------------------------------- 安全


def test_kill_switch_before_run_produces_no_input() -> None:
    """运行前已触发 kill switch：一次都不按键。"""
    runner, backend, capture, validator = _build_runner()
    validator.engage_kill_switch("测试：运行前触发")
    result = runner.run(Coordinate.map_point(112, 100))
    assert result.stop_reason == STOP_KILL_SWITCH
    assert result.iterations == 0
    assert backend.presses == []
    assert capture.grabbed == 0


def test_kill_switch_mid_run_stops_immediately() -> None:
    """运行中触发 kill switch：下一次循环立即停止，不再按键。"""
    runner, backend, _, validator = _build_runner()

    def _engage(_seconds: float) -> None:
        validator.engage_kill_switch("测试：运行中触发")

    runner, backend, capture, validator = _build_runner(sleep=_engage)
    result = runner.run(Coordinate.map_point(112, 100))
    assert result.stop_reason == STOP_KILL_SWITCH
    # 按键按下后、松开前被 kill switch 打断，这一次循环没有完成，
    # 因此 iterations=0、trace 为空是诚实的结果（不虚报已完成）。
    assert result.iterations == 0
    assert result.trace == ()
    assert backend.presses == [KEY_RIGHT]
    assert backend.stopped
    assert capture.grabbed == 1


def test_kill_switch_after_engage_rejects_input() -> None:
    """kill switch 触发后，validator 直接拒绝输入（不是静默丢弃）。"""
    _, backend, _, validator = _build_runner()
    validator.engage_kill_switch("测试")
    assert validator.kill_switch_engaged
    assert backend.stopped


def test_locate_failure_never_triggers_input() -> None:
    """低置信度 / 定位失败时绝不按键（硬约束 5）。"""
    runner, backend, _, _ = _build_runner(with_character=False)
    result = runner.run(Coordinate.map_point(112, 100))
    assert not result.arrived
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert backend.presses == []


def test_input_injection_failure_stops_loop() -> None:
    """注入失败（如 UIPI）必须当作失败处理，不能假装已执行。"""
    world = _World(100, 100)
    backend = _RecordingBackend(world, fail_press=True)
    runner, backend, _, _ = _build_runner(world=world, backend=backend)
    result = runner.run(Coordinate.map_point(112, 100))
    assert not result.arrived
    assert result.stop_reason.startswith(STOP_INPUT_FAILED)
    assert backend.presses == []


def test_goal_must_be_map_coordinate() -> None:
    """硬约束 3：goal 必须是 map 坐标。"""
    runner, _, _, _ = _build_runner()
    with pytest.raises(RunnerError, match="goal 必须是 map 坐标"):
        runner.run(Coordinate.viewport_point(112, 100))
    with pytest.raises(RunnerError, match="goal 必须是 Coordinate"):
        runner.run((112, 100))  # type: ignore[arg-type]


def test_runner_constructor_validation() -> None:
    """构造参数类型必须校验。"""
    _, backend, capture, validator = _build_runner()
    with pytest.raises(RunnerError, match="locator 必须是 CharacterLocator"):
        RouteRunner(
            capture=capture,
            locator="x",  # type: ignore[arg-type]
            backend=backend,
            validator=validator,
            strategy=__import__("decision.strategy", fromlist=["make_strategy"]).make_strategy(),
        )


# ----------------------------------------------------------- 带路径规划


def test_loop_with_graph_plan_records_next_waypoint() -> None:
    """带路线图时，循环按路径途经点推进，并记录下一个途经点。"""
    graph = build_graph(_platform_route())
    runner, backend, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(112, 100), graph=graph)
    assert result.arrived
    assert result.plan is not None
    assert len(result.plan.nodes) == 13  # 100 -> 112（步长 1，含两端点）
    for record in result.trace:
        assert record.next_waypoint is not None
        assert record.next_waypoint.is_map
    assert backend.presses == [KEY_RIGHT] * 4


def test_loop_with_graph_reports_plan_failure() -> None:
    """角色离路线太远时寻路失败，循环安全停止且不按键。"""
    graph = build_graph(_platform_route())
    world = _World(100, 200)  # 距路线 y=100 有 100 个单位，远超吸附容差 20
    runner, backend, _, _ = _build_runner(world=world)
    result = runner.run(Coordinate.map_point(112, 100), graph=graph)
    assert not result.arrived
    assert result.stop_reason.startswith(STOP_PLAN_FAILED)
    assert backend.presses == []


# ----------------------------------------------------------- 范围纪律


def test_runner_has_no_combat_logic() -> None:
    """本阶段明确不做打怪：runner 不得含攻击/血蓝/死亡/回城逻辑。"""
    source = inspect.getsource(__import__("loop.route_runner", fromlist=["*"]))
    forbidden = (
        "attack",
        "combat",
        "monster",
        "damage",
        "death",
        "return_town",
        "hp_",
        "mp_",
    )
    offenders = [
        word for word in forbidden if re.search(rf"\b{word}\b", source, re.IGNORECASE)
    ]
    assert offenders == [], f"阶段 4 第二部分不应含打怪逻辑，发现：{offenders}"


def test_str_forms() -> None:
    """对象字符串便于日志排查。"""
    runner, _, _, _ = _build_runner()
    assert "RouteRunner" in str(runner)
    assert "CharacterLocator" in str(runner.locator)
    assert "Located" in str(
        CharacterLocator(_character_template()).locate(
            _WorldCapture(_World(100, 100), _character_template()).grab()
        )
    )
    assert "RunResult" in str(runner.run(Coordinate.map_point(112, 100)))
