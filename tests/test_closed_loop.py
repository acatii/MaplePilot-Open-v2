"""阶段 4 第三部分：loop/runner.py 闭环执行器测试（Mock 帧推演）。

测试策略：不碰真实游戏，用**合成的 Mock 截图帧**推演闭环——

- Mock 帧里画一个灰色外框小地图 + 一个亮黄色圆点（角色位置）；
- 假输入后端在收到按键后推动"模拟世界"，下一帧把小黄点画到新位置；
- 于是 ``截图 -> 视觉定位 -> 换算 world 坐标 -> 比较误差 -> 按键 -> 再截图``
  这一整条链路真的跑起来，坐标是被**推演**出来的，不是查表查出来的。

覆盖验收点：
- 视觉定位 + 闭环执行真的收敛（arrived=True，误差进入容差）；
- **反馈驱动**：世界每次移动的距离与任何"时长表"无关，循环照样收敛；
- **卡住检测**：按键后坐标没变即判定卡住，自动小跳脱困后继续闭环；
- 连续卡住且小跳无效时安全停止，并挂 kill switch；
- 安全上限：最多 5 次循环、单次按住 ≤ 0.2 秒（humanizer 给更长也被夹紧）；
- kill switch：运行前触发零输入，运行中触发立即停止；
- 低置信度 / 定位失败 / 未标定绝不触发输入（硬约束 5）；
- 硬约束 3：goal 必须是 map 坐标，循环记录里的坐标都带 system；
- 本模块不含查表逻辑，也不含打怪逻辑。
"""

from __future__ import annotations

import ast
import inspect
import logging
import re

import numpy as np
import pytest

from behavior.input_humanizer import BehaviorProfile, InputHumanizer
from behavior.random_source import RandomSource
from capture.provider import (
    CAPTURE_SOURCE_MOCK,
    CaptureProvider,
    DpiInfo,
    Frame,
    Roi,
    WindowInfo,
)
from decision.strategy import make_strategy
from input.backend import InputBackend, InputInjectionError, ScreenBounds
from loop.layered_locator import LayeredSelfLocator, LayeredSelfLocatorAdapter
from loop.runner import (
    DEFAULT_ARRIVAL_TOLERANCE,
    DEFAULT_JUMP_KEY,
    DEFAULT_KEY_HOLD_SECONDS,
    DEFAULT_STEP_ESCAPE_KEY,
    MAX_ITERATIONS,
    MAX_KEY_HOLD_SECONDS,
    STOP_ARRIVED,
    STOP_ARRIVED_SUBPIXEL,
    STOP_INPUT_FAILED,
    STOP_KILL_SWITCH,
    STOP_LOCATE_FAILED,
    STOP_MAX_ITERATIONS,
    STOP_NOT_CALIBRATED,
    STOP_STUCK,
    ClosedLoopResult,
    ClosedLoopRunner,
    LoopError,
    LoopLimits,
    LoopStep,
)
from perception.self_locator import MinimapRoi, SelfLocator, SelfPosition
from safety.validator import SafetyValidator
from spatial.coordinate import Coordinate
from spatial.minimap_map import (
    AffineMinimapMapper,
    MinimapCalibration,
    MinimapToWorldMapper,
    UncalibratedMinimapMapper,
)

# ----------------------------------------------------------- Mock 帧参数

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MINI_LEFT = 400
MINI_TOP = 20
MINI_SIDE = 200
BORDER = 4
#: 小地图内相对坐标 -> world 坐标的标定（1 像素 = 1 地图单位）。
MAP_SCALE = 1.0
#: 角色标记**真实颜色**：黄色 (230,220,40) 按 Frame 的 RGB 契约解释 ->
#: RGB2HSV H≈28.4、S≈211、V≈230，与定位器默认色相区间（HUE_YELLOW_* = [8,36]）一致；
#: 历史 _BGR 后缀是通道混淆时代的命名。
MARKER_RGB = (230, 220, 40)


def make_mock_frame(
    dot: tuple[float, float],
    *,
    border_value: int = 150,
    seed: int = 7,
    draw_minimap: bool = True,
    draw_dot: bool = True,
) -> Frame:
    """构造一帧 Mock 截图：灰色小地图外框 + 真实黄色角色标记圆点。

    标记颜色必须与 perception.self_locator 的默认色相一致：角色标记的**真实颜色是黄色**
    （Frame 契约是 RGB，RGB2HSV 下 H≈29.4）；早期误按 BGR 解释才把它叫成"青色"。
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    img[:, :] = (24, 26, 30)
    noise = rng.integers(-8, 8, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if not draw_minimap:
        return Frame(data=img, source=CAPTURE_SOURCE_MOCK, captured_at=0.0)

    inner = np.full((MINI_SIDE, MINI_SIDE, 3), (46, 78, 120), dtype=np.uint8)
    inner_noise = rng.integers(-12, 12, size=inner.shape, dtype=np.int16)
    inner = np.clip(inner.astype(np.int16) + inner_noise, 0, 255).astype(np.uint8)
    img[MINI_TOP : MINI_TOP + MINI_SIDE, MINI_LEFT : MINI_LEFT + MINI_SIDE] = inner

    gray = (border_value, border_value, border_value)
    top, bottom = MINI_TOP, MINI_TOP + MINI_SIDE
    left, right = MINI_LEFT, MINI_LEFT + MINI_SIDE
    img[top : top + BORDER, left:right] = gray
    img[bottom - BORDER : bottom, left:right] = gray
    img[top:bottom, left : left + BORDER] = gray
    img[top:bottom, right - BORDER : right] = gray

    if draw_dot:
        radius = 5
        center_x = MINI_LEFT + int(round(dot[0]))
        center_y = MINI_TOP + int(round(dot[1]))
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disk = (yy * yy + xx * xx) <= radius * radius
        y0, y1 = center_y - radius, center_y + radius + 1
        x0, x1 = center_x - radius, center_x + radius + 1
        img[y0:y1, x0:x1][disk] = MARKER_RGB
    return Frame(data=img, source=CAPTURE_SOURCE_MOCK, captured_at=0.0)


# ----------------------------------------------------------- 模拟世界


class _MiniWorld:
    """模拟游戏世界：角色位置就是小地图里的黄点位置。

    ``blocked`` 为真时方向键推不动角色（模拟被地形卡住），
    只有小跳（space）能解除卡住——这正是闭环要处理的情形。
    """

    def __init__(
        self,
        x: float,
        y: float,
        *,
        step: float = 10.0,
        blocked: bool = False,
        jump_unblocks: bool = True,
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.step = float(step)
        self.blocked = blocked
        self.jump_unblocks = jump_unblocks
        self.moves: list[tuple[str, float, float]] = []

    def advance(self, key: str) -> None:
        """按方向移动；卡住时方向键无效，小跳解除卡住。"""
        if key == DEFAULT_JUMP_KEY:
            self.moves.append((key, self.x, self.y))
            if self.jump_unblocks:
                self.blocked = False
            return
        if self.blocked:
            self.moves.append((key, self.x, self.y))
            return
        if key == "right":
            self.x += self.step
        elif key == "left":
            self.x -= self.step
        elif key == "down":
            # 地图 y 轴与屏幕同向、向下为正（实测约定）：按 down 使 world y 增大。
            self.y += self.step
        elif key == "up":
            self.y -= self.step
        else:
            raise AssertionError(f"模拟世界收到了非方向键：{key!r}")
        self.moves.append((key, self.x, self.y))


class _MiniWorldCapture(CaptureProvider):
    """每次 grab 都把当前黄点画进 Mock 帧。"""

    name = CAPTURE_SOURCE_MOCK

    def __init__(
        self,
        world: _MiniWorld,
        *,
        border_value: int = 150,
        draw_minimap: bool = True,
        draw_dot: bool = True,
    ) -> None:
        self._world = world
        self._border_value = border_value
        self._draw_minimap = draw_minimap
        self._draw_dot = draw_dot
        self.grabbed = 0

    def grab(self, roi: Roi | None = None) -> Frame:
        self.grabbed += 1
        frame = make_mock_frame(
            (self._world.x, self._world.y),
            border_value=self._border_value,
            draw_minimap=self._draw_minimap,
            draw_dot=self._draw_dot,
        )
        return frame if roi is None else frame.crop(roi)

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
    """内存假后端：记录调用，并在 release 时推动模拟世界。"""

    def __init__(
        self,
        world: _MiniWorld | None = None,
        *,
        fail_press: bool = False,
        on_release=None,
    ) -> None:
        super().__init__(ScreenBounds(width=FRAME_WIDTH, height=FRAME_HEIGHT))
        self.calls: list[tuple[str, object]] = []
        self.world = world
        self.fail_press = fail_press
        self.on_release = on_release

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
        if self.on_release is not None:
            self.on_release(normalized)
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


def _identity_mapper() -> AffineMinimapMapper:
    """1 像素 = 1 地图单位、无翻转的标定（测试用已知坐标系）。"""
    return AffineMinimapMapper(
        MinimapCalibration(scale_x=MAP_SCALE, scale_y=MAP_SCALE, flip_y=False)
    )


def _build_runner(
    *,
    world: _MiniWorld | None = None,
    backend: _RecordingBackend | None = None,
    mapper=None,
    limits: LoopLimits | None = None,
    humanizer: InputHumanizer | None = None,
    validator: SafetyValidator | None = None,
    min_confidence: float = 0.5,
    capture: CaptureProvider | None = None,
    strategy=None,
    sleep=None,
    use_physical_model: bool = False,
    tracker_config=None,
) -> tuple[ClosedLoopRunner, _RecordingBackend, CaptureProvider, SafetyValidator]:
    world = _MiniWorld(60, 120) if world is None else world
    capture = _MiniWorldCapture(world) if capture is None else capture
    backend = _RecordingBackend(world) if backend is None else backend
    validator = SafetyValidator() if validator is None else validator
    # 测试默认把卡死超时设成极小值（1e-6 秒），
    # 这样"已按键且位置没变"一发生就判卡，既能验证卡死/脱困路径，
    # 又不必真等 2.5 秒。生产默认仍是 DEFAULT_STUCK_TIMEOUT_SECONDS = 2.5。
    #
    # 为什么不能设 0：代码里 0 是"禁用卡死判定"的哨兵值
    # （stuck_timeout > 0.0 才生效），设 0 会让卡死永不触发。
    if limits is None:
        limits = LoopLimits(stuck_timeout_seconds=1e-6)
    runner = ClosedLoopRunner(
        capture=capture,
        locator=SelfLocator(),
        mapper=_identity_mapper() if mapper is None else mapper,
        backend=backend,
        validator=validator,
        strategy=make_strategy() if strategy is None else strategy,
        humanizer=humanizer,
        limits=limits,
        min_confidence=min_confidence,
        sleep=(lambda _s: None) if sleep is None else sleep,
        use_physical_model=use_physical_model,
        tracker_config=tracker_config,
    )
    return runner, backend, capture, validator


# ----------------------------------------------------------- 硬性数值


def test_hard_safety_limits_are_literal() -> None:
    """本轮任务要求的安全上限必须是代码里的硬常量。"""
    assert MAX_ITERATIONS == 5
    assert MAX_KEY_HOLD_SECONDS == 0.2


def test_default_hold_is_about_one_tenth_second() -> None:
    """用户要求"按约 0.1 秒"，且必须小于硬上限。"""
    assert DEFAULT_KEY_HOLD_SECONDS == pytest.approx(0.1)
    assert DEFAULT_KEY_HOLD_SECONDS < MAX_KEY_HOLD_SECONDS


def test_limits_cannot_exceed_hard_caps() -> None:
    """上限只能调小不能调大。"""
    with pytest.raises(LoopError, match="max_iterations"):
        LoopLimits(max_iterations=MAX_ITERATIONS + 1)
    with pytest.raises(LoopError, match="max_iterations"):
        LoopLimits(max_iterations=0)
    with pytest.raises(LoopError, match="max_key_hold_seconds"):
        LoopLimits(max_key_hold_seconds=MAX_KEY_HOLD_SECONDS + 0.1)
    with pytest.raises(LoopError, match="max_key_hold_seconds"):
        LoopLimits(max_key_hold_seconds=0.0)
    with pytest.raises(LoopError, match="arrival_tolerance"):
        LoopLimits(arrival_tolerance=0)
    with pytest.raises(LoopError, match="stuck_jump_limit"):
        LoopLimits(stuck_jump_limit=-1)
    # 调小是允许的。
    limits = LoopLimits(max_iterations=3, max_key_hold_seconds=0.1, arrival_tolerance=1)
    assert limits.max_iterations == 3
    assert "LoopLimits(" in str(limits)


def test_runner_rejects_bad_arguments() -> None:
    """构造参数类型/取值错误一律抛 LoopError，不静默容忍。"""
    world = _MiniWorld(60, 120)
    capture = _MiniWorldCapture(world)
    backend = _RecordingBackend(world)
    validator = SafetyValidator()
    common = dict(
        capture=capture,
        locator=SelfLocator(),
        mapper=_identity_mapper(),
        backend=backend,
        validator=validator,
        strategy=make_strategy(),
    )
    with pytest.raises(LoopError, match="locator 必须实现 LocatorLike"):
        ClosedLoopRunner(**{**common, "locator": "not-a-locator"})  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="mapper 必须是 MinimapToWorldMapper"):
        ClosedLoopRunner(**{**common, "mapper": "not-a-mapper"})  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="backend 必须是 InputBackend"):
        ClosedLoopRunner(**{**common, "backend": "not-a-backend"})  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="strategy 必须是 RouteStrategy"):
        ClosedLoopRunner(**{**common, "strategy": "not-a-strategy"})  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="min_confidence"):
        ClosedLoopRunner(**{**common, "min_confidence": 1.5})
    with pytest.raises(LoopError, match="limits 必须是 LoopLimits"):
        ClosedLoopRunner(**{**common, "limits": "not-limits"})  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="sleep 必须可调用"):
        ClosedLoopRunner(**{**common, "sleep": "not-callable"})  # type: ignore[arg-type]


class _WhiteFrameCapture(CaptureProvider):
    """固定返回一帧"白框小地图"的截图器（仅用于接线验证）。"""

    name = CAPTURE_SOURCE_MOCK

    def __init__(self, frame: Frame) -> None:
        self._frame = frame
        self.grabbed = 0

    def grab(self, roi: Roi | None = None) -> Frame:
        self.grabbed += 1
        return self._frame.crop(roi)

    def window_info(self) -> WindowInfo:
        return WindowInfo(
            title="mock-white-minimap",
            hwnd=None,
            left=0,
            top=0,
            width=self._frame.width,
            height=self._frame.height,
            visible=True,
            source=CAPTURE_SOURCE_MOCK,
        )

    def dpi(self) -> DpiInfo:
        return DpiInfo(scale=1.0, dpi=96, aware=True, source=CAPTURE_SOURCE_MOCK)


def _make_white_minimap_frame(dot: tuple[int, int] = (30, 20)) -> Frame:
    """白框 134x87 + 暗内容区 + 黄色角色标记（供分层第一/二层识别）。"""
    img = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    img[:, :] = (24, 26, 30)
    left, top, width, height = 20, 24, 134, 87
    img[top : top + height, left : left + width] = (255, 255, 255)
    img[top + 1 : top + height - 1, left + 1 : left + width - 1] = (60, 60, 60)
    cx, cy = left + 1 + dot[0], top + 1 + dot[1]
    img[cy - 3 : cy + 3, cx - 3 : cx + 3] = MARKER_RGB
    return Frame(data=img, source=CAPTURE_SOURCE_MOCK, captured_at=0.0)


def test_runner_accepts_layered_adapter_and_locate_world_works() -> None:
    """接线后：runner 接受适配器，定位链路走白框第一层，world 由 runner mapper 统一换算。"""
    adapter = LayeredSelfLocatorAdapter(LayeredSelfLocator(fallback_to_structure=False))
    capture = _WhiteFrameCapture(_make_white_minimap_frame())
    runner = ClosedLoopRunner(
        capture=capture,
        locator=adapter,
        mapper=_identity_mapper(),
        backend=_RecordingBackend(_MiniWorld(60, 120)),
        validator=SafetyValidator(),
        strategy=make_strategy(),
    )
    assert runner.locator is adapter
    fix = runner._locate_world()
    assert fix.position.source == "marker_solid"
    assert fix.position.minimap.width == 124 and fix.position.minimap.height == 85
    # mapper 输出为整数 world 坐标（四舍五入），故与适配器像素坐标按 round 对齐。
    assert fix.world.x == round(fix.position.minimap_x)
    assert fix.world.y == round(fix.position.minimap_y)
    assert capture.grabbed == 1


def test_goal_must_be_map_coordinate() -> None:
    """硬约束 3：goal 必须带 map 系统标识。"""
    runner, backend, capture, _ = _build_runner()
    with pytest.raises(LoopError, match="goal 必须是 Coordinate"):
        runner.run("not-a-coordinate")  # type: ignore[arg-type]
    with pytest.raises(LoopError, match="goal 必须是 map 坐标"):
        runner.run(Coordinate.viewport_point(80, 120))
    assert backend.calls == []
    assert capture.grabbed == 0


# ----------------------------------------------------------- 视觉定位闭环收敛


def test_closed_loop_converges_on_mock_frames() -> None:
    """核心验收点：Mock 帧 -> 视觉定位 -> 闭环执行，误差进入容差即到达。"""
    world = _MiniWorld(60, 120)
    runner, backend, capture, _ = _build_runner(world=world)
    goal = Coordinate.map_point(80, 120)

    result = runner.run(goal)

    assert isinstance(result, ClosedLoopResult)
    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED
    assert result.final_world is not None
    assert abs(result.final_world.x - goal.x) < DEFAULT_ARRIVAL_TOLERANCE
    assert abs(result.final_world.y - goal.y) < DEFAULT_ARRIVAL_TOLERANCE
    # 方向由实时误差决定：目标在右侧，所以按的就是 right。
    assert backend.presses == ["right"] * len(backend.presses)
    assert backend.presses, "闭环必须真的按下方向键"
    assert result.jumps == 0
    # 闭环不变量：每按一次键之后都必须有一张新截图来验证结果。
    assert capture.grabbed == len(backend.presses) + 1
    assert world.x > 60


def test_closed_loop_records_carry_confidence_source_reason() -> None:
    """验收门：循环记录必须含 confidence / source / 决策理由 / 前后坐标。"""
    runner, _, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(80, 120))

    assert result.steps
    for step in result.steps:
        assert isinstance(step, LoopStep)
        assert 0.0 <= step.confidence <= 1.0
        assert step.source
        assert step.reason
        assert step.key in {"left", "right", "up", "down"}
        assert step.world.is_map and step.target.is_map
        assert step.world_after is None or step.world_after.is_map
        assert step.hold_seconds <= MAX_KEY_HOLD_SECONDS
        text = str(step)
        assert "confidence=" in text
        assert "source=" in text
        assert "reason=" in text
        assert "stuck=" in text
    assert "ClosedLoopResult(" in str(result)


def test_loop_is_feedback_driven_not_lookup_table() -> None:
    """**关键差异**：世界每次只移动 7 个单位，循环照样收敛。

    开环查表依赖"按多久走多远"的固定映射；这里的步长与任何时长表无关，
    收敛完全来自"按键 -> 重新截图 -> 重新算误差"。
    """
    world = _MiniWorld(60, 120, step=7.0)
    runner, backend, capture, _ = _build_runner(world=world)
    goal = Coordinate.map_point(81, 120)

    result = runner.run(goal)

    assert result.arrived
    assert abs(result.final_world.x - goal.x) < DEFAULT_ARRIVAL_TOLERANCE
    assert capture.grabbed == len(backend.presses) + 1
    # 每次按键后记录到的坐标都在变化 —— 说明每一步都在重新观察。
    seen = [step.world_after.x for step in result.steps if step.world_after is not None]
    assert seen == sorted(seen)
    assert len(set(seen)) == len(seen)


def test_closed_loop_moves_vertically_too() -> None:
    """纵向误差同样由闭环处理（y 向下为正，目标在下方就按 down）。"""
    world = _MiniWorld(60, 120)
    runner, backend, _, _ = _build_runner(world=world)
    goal = Coordinate.map_point(60, 140)

    result = runner.run(goal)

    assert result.arrived
    assert result.final_world is not None
    assert abs(result.final_world.y - goal.y) < DEFAULT_ARRIVAL_TOLERANCE
    assert set(backend.presses) == {"down"}


def test_arrival_tolerance_is_strictly_less_than() -> None:
    """到达判定是 |误差| < 容差（严格小于），不是 <=。"""
    # 容差 2：从 60 走一步到 61，dx=1 < 2 即到达。
    world_loose = _MiniWorld(60, 120, step=1.0)
    runner_loose, _, _, _ = _build_runner(
        world=world_loose, limits=LoopLimits(arrival_tolerance=2)
    )
    result_loose = runner_loose.run(Coordinate.map_point(62, 120))

    # 容差 1：dx=1 不满足 < 1，必须再走一步到 62（dx=0）。
    # 决策层的到达死区设 0，避免它先于容差判定宣布到达。
    world_tight = _MiniWorld(60, 120, step=1.0)
    runner_tight, _, _, _ = _build_runner(
        world=world_tight,
        limits=LoopLimits(arrival_tolerance=1),
        strategy=make_strategy(arrival_dead_zone=0),
    )
    result_tight = runner_tight.run(Coordinate.map_point(62, 120))

    assert result_loose.arrived and result_tight.arrived
    assert result_loose.final_world.x == 61
    assert result_tight.final_world.x == 62
    assert len(result_loose.steps) < len(result_tight.steps)


def test_loop_stops_at_max_iterations() -> None:
    """目标太远时在第 5 次循环后停止，不会无限跑。"""
    world = _MiniWorld(60, 120, step=10.0)
    runner, backend, _, _ = _build_runner(world=world)
    result = runner.run(Coordinate.map_point(199, 120))

    assert not result.arrived
    assert result.stop_reason == STOP_MAX_ITERATIONS
    assert result.iterations == MAX_ITERATIONS == 5
    assert len(backend.presses) == MAX_ITERATIONS


def test_loop_respects_smaller_iteration_limit() -> None:
    """上限可调小：2 次后停止。"""
    world = _MiniWorld(60, 120, step=10.0)
    runner, backend, _, _ = _build_runner(world=world, limits=LoopLimits(max_iterations=2))
    result = runner.run(Coordinate.map_point(199, 120))

    assert result.iterations == 2
    assert len(backend.presses) == 2
    assert result.stop_reason == STOP_MAX_ITERATIONS


def test_key_hold_never_exceeds_cap() -> None:
    """humanizer 给出 0.6 秒按住时长，闭环必须夹紧到 0.2 秒。"""
    profile = BehaviorProfile(key_hold_base=0.6, key_hold_sigma=0.0)
    humanizer = InputHumanizer(profile=profile, random_source=RandomSource(enabled=False))
    assert humanizer.key_hold_duration("right") >= 0.5

    runner, _, _, _ = _build_runner(humanizer=humanizer)
    result = runner.run(Coordinate.map_point(80, 120))

    assert result.steps
    for step in result.steps:
        assert step.hold_seconds == pytest.approx(MAX_KEY_HOLD_SECONDS)


def test_hold_seconds_follow_humanizer_when_below_cap() -> None:
    """未超上限时按 humanizer 的时长按键（不是写死的常数）。"""
    profile = BehaviorProfile(key_hold_base=0.08, key_hold_sigma=0.0)
    humanizer = InputHumanizer(profile=profile, random_source=RandomSource(enabled=False))
    runner, _, _, _ = _build_runner(humanizer=humanizer)
    result = runner.run(Coordinate.map_point(80, 120))

    assert result.steps
    for step in result.steps:
        assert 0.0 < step.hold_seconds <= MAX_KEY_HOLD_SECONDS
        assert step.hold_seconds == pytest.approx(0.08, abs=1e-6)


# ----------------------------------------------------------- 卡住检测与小跳脱困


def test_stuck_detected_and_jump_recovers() -> None:
    """卡住 -> 先"按上"跨台阶 -> 仍卡住才小跳 -> 重新定位 -> 继续闭环。

    参考 A 项目跳跃微操：连续按方向键却不动，常见原因是脚下有台阶/斜坡边缘，
    先向上跨越比盲目小跳更省动作。这里 MiniWorld 的 up 同样推不动（纯平地
    阻塞），因此最终仍由小跳脱困——两条路径都被覆盖。
    """
    world = _MiniWorld(60, 120, step=10.0, blocked=True)
    runner, backend, capture, _ = _build_runner(world=world)
    result = runner.run(Coordinate.map_point(80, 120))

    assert result.arrived
    # 第一次脱困是"按上跨台阶"，第二次才升级为小跳。
    assert result.step_escapes == 1
    assert result.jumps == 1
    first, second = result.steps[0], result.steps[1]
    assert first.stuck
    assert first.escape_kind == "step"
    assert first.jump_key == DEFAULT_STEP_ESCAPE_KEY
    assert first.jump_hold_seconds <= MAX_KEY_HOLD_SECONDS
    assert second.stuck
    assert second.escape_kind == "jump"
    assert second.jump_key == DEFAULT_JUMP_KEY
    assert second.jump_hold_seconds <= MAX_KEY_HOLD_SECONDS
    assert DEFAULT_STEP_ESCAPE_KEY in backend.presses
    assert DEFAULT_JUMP_KEY in backend.presses
    # 每次脱困之后必须重新截图（绝不能拿跳跃前的坐标当下一轮起点）。
    assert capture.grabbed >= len(backend.presses)




class _LagCapture(_MiniWorldCapture):
    """模拟真机渲染延迟：按键释放后的第一帧仍返回旧位置。"""

    def __init__(self, world: _MiniWorld) -> None:
        super().__init__(world)
        self.lag_once = False
        self._last = (world.x, world.y)

    def grab(self, roi: Roi | None = None) -> Frame:
        if self.lag_once:
            self.lag_once = False
            frame = make_mock_frame(self._last)
            self.grabbed += 1
            return frame if roi is None else frame.crop(roi)
        self._last = (self._world.x, self._world.y)
        return super().grab(roi)


def test_laggy_first_frame_is_not_mistaken_as_stuck() -> None:
    """真机回归：按键后首帧仍是旧位置时，二次确认应识别出移动，不得判卡住。"""
    world = _MiniWorld(60, 120, step=10.0)
    capture = _LagCapture(world)
    backend = _RecordingBackend(
        world, on_release=lambda _key: setattr(capture, "lag_once", True)
    )
    runner, backend, capture, _ = _build_runner(world=world, capture=capture, backend=backend)
    result = runner.run(Coordinate.map_point(80, 120))

    assert result.arrived
    assert result.step_escapes == 0
    assert result.jumps == 0
    assert all(not step.stuck for step in result.steps)
    assert DEFAULT_STEP_ESCAPE_KEY not in backend.presses
    assert DEFAULT_JUMP_KEY not in backend.presses




def test_post_press_arrival_stops_immediately() -> None:
    """丁：按键后进入容差立即停止（不替换循环开头判定）。"""
    world = _MiniWorld(60, 120, step=10.0)
    runner, backend, _, _ = _build_runner(world=world)
    # 起点 dx=11 不满足 <2；按一次 right 到 70，dx=1 <2 -> 按键后应判到达。
    result = runner.run(Coordinate.map_point(71, 120))

    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED
    assert len(backend.presses) == 1
    assert len(result.steps) == 1
    assert result.final_world is not None
    # 模拟帧的质心可能落在 70/71（半像素取整）；关键是一次按键后即判到达。
    assert abs(result.final_world.x - 71) <= 1


def test_post_press_arrival_keeps_looping_when_not_reached() -> None:
    """丁：按键后仍未到达时必须继续循环，不能提前停。"""
    world = _MiniWorld(60, 120, step=10.0)
    runner, backend, _, _ = _build_runner(world=world)
    result = runner.run(Coordinate.map_point(200, 120))

    assert not result.arrived
    assert result.stop_reason == STOP_MAX_ITERATIONS
    assert len(backend.presses) == MAX_ITERATIONS
    assert len(result.steps) == MAX_ITERATIONS


class _LagTwiceCapture(_MiniWorldCapture):
    """模拟较长渲染延迟：按键释放后连续两帧返回旧位置。"""

    def __init__(self, world: _MiniWorld) -> None:
        super().__init__(world)
        self.lag_remaining = 0
        self._last = (world.x, world.y)

    def grab(self, roi: Roi | None = None) -> Frame:
        if self.lag_remaining > 0:
            self.lag_remaining -= 1
            frame = make_mock_frame(self._last)
            self.grabbed += 1
            return frame if roi is None else frame.crop(roi)
        self._last = (self._world.x, self._world.y)
        return super().grab(roi)


def test_two_lagging_frames_are_not_stuck() -> None:
    """乙：第一次确认旧、第二次确认新 -> 不判 stuck。"""
    world = _MiniWorld(60, 120, step=10.0)
    capture = _LagTwiceCapture(world)
    backend = _RecordingBackend(
        world, on_release=lambda _key: setattr(capture, "lag_remaining", 2)
    )
    runner, backend, capture, _ = _build_runner(world=world, capture=capture, backend=backend)
    result = runner.run(Coordinate.map_point(71, 120))

    assert result.arrived
    assert all(not step.stuck for step in result.steps)
    assert DEFAULT_STEP_ESCAPE_KEY not in backend.presses
    assert DEFAULT_JUMP_KEY not in backend.presses


def test_two_old_confirms_are_judged_stuck() -> None:
    """乙：两次确认都读旧位置 -> 判 stuck 并触发脱困。"""
    world = _MiniWorld(60, 120, step=10.0, blocked=True)
    runner, backend, _, _ = _build_runner(world=world)
    result = runner.run(Coordinate.map_point(100, 120))

    assert result.steps
    assert result.steps[0].stuck
    assert DEFAULT_STEP_ESCAPE_KEY in backend.presses




def test_stuck_confirmation_logs_each_attempt(caplog) -> None:
    """乙审计日志：两次确认都要输出序号/world/像素/world_shift/minimap_shift/判定。"""
    world = _MiniWorld(60, 120, step=10.0, blocked=True)
    runner, _, _, _ = _build_runner(world=world)
    with caplog.at_level(logging.INFO, logger="loop.runner"):
        runner.run(Coordinate.map_point(100, 120))

    messages = [r.getMessage() for r in caplog.records if "卡住确认" in r.getMessage()]
    assert len(messages) >= 2
    assert "第 1/2 次" in messages[0]
    assert "第 2/2 次" in messages[1]
    assert "pixel=(" in messages[0]
    assert "world_shift=" in messages[0]
    assert "world_shift=" in messages[1]
    assert "minimap_shift=" in messages[0]
    assert "仍卡住" in messages[0]
    assert "仍卡住" in messages[1]


def test_escape_action_logs_before_relocate(caplog) -> None:
    """乙审计日志：按上脱困要输出动作/脱困前 world/fix=None 重新定位标志。"""
    world = _MiniWorld(60, 120, step=10.0, blocked=True)
    runner, _, _, _ = _build_runner(world=world)
    with caplog.at_level(logging.INFO, logger="loop.runner"):
        runner.run(Coordinate.map_point(100, 120))

    messages = [r.getMessage() for r in caplog.records if "脱困动作" in r.getMessage()]
    assert messages
    first = messages[0]
    assert "按上跨台阶" in first or "小跳" in first
    assert "脱困前 world=" in first
    assert "fix=None" in first




class _ScriptedLocator:
    """按脚本返回小地图像素坐标（每帧一个），用于构造残差场景。"""

    def __init__(self, positions: list[tuple[float, float]]) -> None:
        self._positions = positions
        self._index = 0

    def locate(self, frame: Frame) -> SelfPosition:
        px, py = self._positions[min(self._index, len(self._positions) - 1)]
        self._index += 1
        return SelfPosition(
            minimap_x=px,
            minimap_y=py,
            minimap=MinimapRoi(
                left=0, top=0, width=124, height=85, confidence=1.0, source="marker_solid"
            ),
            confidence=0.99,
            source="marker_solid",
            dot_area=20,
            dot_bbox=(0, 0, 6, 6),
        )


class _Scale16Mapper(MinimapToWorldMapper):
    """1 小地图像素 = 16 world（模拟真机量化步长）。"""

    @property
    def calibrated(self) -> bool:
        return True

    def to_world(self, minimap_x: float, minimap_y: float) -> Coordinate:
        return Coordinate.map_point(round(minimap_x * 16), round(minimap_y * 16))

    def to_minimap(self, point: Coordinate) -> tuple[float, float]:
        return (point.x / 16.0, point.y / 16.0)


def _build_subpixel_runner(positions: list[tuple[float, float]], *, max_iterations: int = 5):
    world = _MiniWorld(0, 0)
    runner = ClosedLoopRunner(
        capture=_MiniWorldCapture(world),
        locator=_ScriptedLocator(positions),
        mapper=_Scale16Mapper(),
        backend=_RecordingBackend(None),
        validator=SafetyValidator(),
        strategy=make_strategy(),
        limits=LoopLimits(max_iterations=max_iterations, arrival_tolerance=2),
    )
    return runner


def test_subpixel_residual_arrives_directly() -> None:
    """起点即残差 (9,2)：max<16 且小地图 <1px -> 判到达（残差亚像素），不按键、不判卡住。"""
    runner = _build_subpixel_runner([(0.0, 0.0)])
    result = runner.run(Coordinate.map_point(9, 2))

    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED_SUBPIXEL
    assert result.iterations == 0
    assert result.steps == ()


def test_subpixel_residual_after_one_press_arrives() -> None:
    """按 1 步后剩余 dx=9（<16、<1px）：按键后判到达，不继续按、不判 stuck。"""
    runner = _build_subpixel_runner([(0.0, 0.0), (1.0, 0.0)])
    result = runner.run(Coordinate.map_point(25, 2))

    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED_SUBPIXEL
    assert result.iterations == 1
    assert result.final_world == Coordinate.map_point(16, 0)


def test_residual_20_world_continues_pressing() -> None:
    """剩余 dx=20（>=16）不判亚像素到达，继续按键；第二步后剩余 4 才判到达。"""
    runner = _build_subpixel_runner([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
    result = runner.run(Coordinate.map_point(36, 2))

    assert result.arrived
    assert result.stop_reason == STOP_ARRIVED_SUBPIXEL
    assert result.iterations == 2
    assert result.final_world == Coordinate.map_point(32, 0)


def test_permanent_stuck_stops_safely_and_engages_kill_switch() -> None:
    """小跳也救不回来时：安全停止 + 挂 kill switch，绝不无限重试。"""
    world = _MiniWorld(60, 120, step=10.0, blocked=True, jump_unblocks=False)
    runner, backend, _, validator = _build_runner(
        world=world,
        # stuck_timeout_seconds 必须显式给：生产默认 2.5 秒是为了让真机
        # 有足够时间完成"加速->行走->减速"，但测试不必真等 2.5 秒。
        limits=LoopLimits(stuck_jump_limit=1, stuck_timeout_seconds=1e-6),
    )
    result = runner.run(Coordinate.map_point(199, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_STUCK)
    # stuck_jump_limit=1 时：第 1 次卡住先按上跨台阶，第 2 次卡住即判定不可恢复。
    assert result.step_escapes == 1
    assert result.jumps == 0
    assert validator.kill_switch_engaged
    # 停止后不再产生任何输入。
    calls_after_stop = len(backend.calls)
    runner.run(Coordinate.map_point(199, 120))
    assert len(backend.calls) == calls_after_stop


# ----------------------------------------------------------- kill switch


def test_kill_switch_before_run_produces_no_input() -> None:
    """运行前已触发 kill switch：一个键都不按，一张图都不截。"""
    runner, backend, capture, validator = _build_runner()
    validator.engage_kill_switch("测试：运行前触发")
    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason == STOP_KILL_SWITCH
    # 触发 kill switch 时后端会被 stop()，但绝不会有任何按键。
    assert backend.presses == []
    assert [kind for kind, _ in backend.calls] == ["stop"]
    assert capture.grabbed == 0


def test_kill_switch_mid_run_stops_immediately() -> None:
    """运行中触发 kill switch：立即停止，后续不再按键。"""
    validator = SafetyValidator()
    runner, backend, _, _ = _build_runner(validator=validator)
    validator.bind_backend(backend)

    calls = {"n": 0}

    def _sleep(_seconds: float) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            validator.engage_kill_switch("测试：运行中触发")

    runner._sleep = _sleep  # noqa: SLF001 - 测试注入，模拟运行中触发
    result = runner.run(Coordinate.map_point(199, 120))

    assert not result.arrived
    assert result.stop_reason == STOP_KILL_SWITCH
    assert len(backend.presses) <= 1
    assert validator.kill_switch_engaged


# ----------------------------------------------------------- 低置信度 / 定位失败


def test_locate_failure_never_triggers_input() -> None:
    """帧内没有小地图：以定位失败结束，一个键都不按（硬约束 5）。"""
    world = _MiniWorld(60, 120)
    capture = _MiniWorldCapture(world, draw_minimap=False)
    runner, backend, _, _ = _build_runner(world=world, capture=capture)

    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert backend.calls == []


def test_low_confidence_never_triggers_input() -> None:
    """置信度低于阈值：同样零输入。"""
    world = _MiniWorld(60, 120)
    capture = _MiniWorldCapture(world, draw_dot=False)
    runner, backend, _, _ = _build_runner(world=world, capture=capture)

    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert backend.calls == []


def test_runner_threshold_rejects_borderline_confidence() -> None:
    """把阈值抬到 0.99：帧置信度够了但黄点不够，也必须零输入。"""
    runner, backend, _, _ = _build_runner(min_confidence=0.99)
    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert backend.calls == []


def test_uncalibrated_mapper_refuses_to_guess() -> None:
    """小地图未标定：拒绝换算，绝不猜测 world 坐标，也绝不按键。"""
    runner, backend, capture, _ = _build_runner(mapper=UncalibratedMinimapMapper())
    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_NOT_CALIBRATED)
    assert backend.calls == []
    assert capture.grabbed == 0
    assert "未标定" in str(runner)


def test_locate_failure_after_press_stops_without_extra_input() -> None:
    """按完键后重新定位失败：如实记录，然后安全停止（不再补按）。"""
    world = _MiniWorld(60, 120)

    class _FailingCapture(_MiniWorldCapture):
        def grab(self, roi: Roi | None = None) -> Frame:
            if self.grabbed >= 1:
                self.grabbed += 1
                return make_mock_frame((world.x, world.y), draw_minimap=False)
            return super().grab(roi)

    runner, backend, _, _ = _build_runner(world=world, capture=_FailingCapture(world))
    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert len(backend.presses) == 1
    assert len(result.steps) == 1
    assert result.steps[0].world_after is None


def test_input_injection_failure_stops_loop() -> None:
    """注入失败：以输入失败结束，绝不静默重试。"""
    world = _MiniWorld(60, 120)
    backend = _RecordingBackend(world, fail_press=True)
    runner, backend, _, _ = _build_runner(world=world, backend=backend)

    result = runner.run(Coordinate.map_point(80, 120))

    assert not result.arrived
    assert result.stop_reason.startswith(STOP_INPUT_FAILED)
    assert backend.presses == []


# ----------------------------------------------------------- 结构与约束自检


def test_loop_step_validates_coordinate_system() -> None:
    """硬约束 3：循环记录里的坐标必须带 system，viewpoint 坐标直接拒绝。"""
    runner, _, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(80, 120))
    step = result.steps[0]

    with pytest.raises(LoopError, match="map 坐标"):
        LoopStep(
            index=step.index,
            world=Coordinate.viewport_point(60, 120),
            target=step.target,
            dx=step.dx,
            dy=step.dy,
            key=step.key,
            reason=step.reason,
            hold_seconds=step.hold_seconds,
            world_after=step.world_after,
            stuck=step.stuck,
            jump_key=step.jump_key,
            jump_hold_seconds=step.jump_hold_seconds,
            confidence=step.confidence,
            source=step.source,
            minimap_x=step.minimap_x,
            minimap_y=step.minimap_y,
        )
    with pytest.raises(LoopError, match="confidence"):
        LoopStep(
            index=1,
            world=step.world,
            target=step.target,
            dx=step.dx,
            dy=step.dy,
            key="right",
            reason="测试",
            hold_seconds=0.1,
            world_after=None,
            stuck=False,
            jump_key=None,
            jump_hold_seconds=0.0,
            confidence=1.5,
            source="hsv_yellow",
            minimap_x=1.0,
            minimap_y=1.0,
        )


def test_loop_step_reports_movement() -> None:
    """``moved`` 就是闭环的反馈证据。"""
    runner, _, _, _ = _build_runner()
    result = runner.run(Coordinate.map_point(80, 120))
    assert result.steps[0].moved
    assert all(step.world_after is not None for step in result.steps)


def test_logs_carry_confidence_and_source(caplog: pytest.LogCaptureFixture) -> None:
    """验收门：运行日志里能看到置信度与来源。"""
    runner, _, _, _ = _build_runner()
    with caplog.at_level(logging.INFO, logger="loop.runner"):
        result = runner.run(Coordinate.map_point(80, 120))

    assert result.arrived
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "confidence=" in text
    assert "source=" in text


def test_runner_module_has_no_lookup_tables() -> None:
    """**架构自检**：闭环执行器不得引入路径表 / 模板匹配 / 开环跑图器。"""
    module = __import__("loop.runner", fromlist=["*"])
    source = inspect.getsource(module)
    tree = ast.parse(source)

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    # 不得依赖路径表 / 路线图 / 模板匹配（那些是开环时代的定位与走法来源）。
    assert "spatial.graph" not in imported
    assert "spatial.route" not in imported
    assert "perception.template" not in imported
    # 必须依赖视觉定位与小地图换算 —— 闭环的两块基石。
    assert "perception.self_locator" in imported
    assert "spatial.minimap_map" in imported
    # 必须走 SafetyValidator 与 InputHumanizer。
    assert "safety.validator" in imported
    assert "behavior.input_humanizer" in imported
    # 旧的开环跑图器不得再出现在这个模块里。
    assert not re.search(r"\bRouteRunner\b", source)
    assert not re.search(r"\bCharacterLocator\b", source)


def test_runner_module_has_no_combat_logic() -> None:
    """本阶段不做打怪：模块源码不含战斗相关标识。"""
    source = inspect.getsource(__import__("loop.runner", fromlist=["*"]))
    for word in ("attack", "combat", "monster", "damage", "death"):
        assert not re.search(rf"\b{word}\b", source, re.IGNORECASE)


def test_runner_binds_kill_switch_to_backend() -> None:
    """构造即绑定后端：调用方忘记绑定时 kill switch 依然能停住后端。"""
    world = _MiniWorld(60, 120)
    backend = _RecordingBackend(world)
    validator = SafetyValidator()
    runner, _, _, _ = _build_runner(world=world, backend=backend, validator=validator)

    validator.engage_kill_switch("测试：绑定验证")
    assert backend.stopped
    assert runner.limits.max_iterations == MAX_ITERATIONS
    assert isinstance(runner.locator, SelfLocator)
    assert runner.mapper.calibrated
    assert runner.min_confidence == pytest.approx(0.5)
    assert "ClosedLoopRunner(" in str(runner)

# ------------------------------------------------- 单帧定位抖动重试（实战修复）


class _FlakyCapture(CaptureProvider):
    """包装真实截图源：前 N 次 grab 返回"没有角色"的帧，模拟瞬时定位失败。

    实测真实客户端上单帧定位约有 25% 概率失败（小地图黄色元素被地面/绳索
    干扰，某帧恰好没有满足面积/长宽比约束的连通块）。这种失败是瞬时的。
    """

    def __init__(self, inner: CaptureProvider, *, fail_first: int) -> None:
        self._inner = inner
        self._fail_first = fail_first
        self._grabs = 0

    @property
    def name(self) -> str:
        return "flaky"

    @property
    def grabs(self) -> int:
        return self._grabs

    def grab(self, roi: Roi | None = None) -> Frame:
        self._grabs += 1
        if self._grabs <= self._fail_first:
            # 返回一张没有角色的帧：定位必然失败。
            empty = _MiniWorld(0, 0)
            return _MiniWorldCapture(empty).grab(roi)
        return self._inner.grab(roi)

    def window_info(self) -> WindowInfo:
        return self._inner.window_info()

    def dpi(self) -> DpiInfo:
        return self._inner.dpi()

    def close(self) -> None:
        self._inner.close()


def test_single_frame_locate_failure_is_retried() -> None:
    """单帧定位失败必须重试：瞬时抖动不该让整次跑图中止。"""
    world = _MiniWorld(60, 120)
    inner = _MiniWorldCapture(world)
    capture = _FlakyCapture(inner, fail_first=1)
    runner, backend, _, _ = _build_runner(world=world, capture=capture)
    result = runner.run(Coordinate.map_point(112, 120))
    assert result.stop_reason != STOP_LOCATE_FAILED
    assert capture.grabs > 1, "没有重试"
    assert backend.presses, "重试后应正常按键"


def test_retry_is_bounded_and_still_fails_safely() -> None:
    """重试有上限：持续失败仍必须安全停下，且绝不按键。"""
    world = _MiniWorld(60, 120)
    inner = _MiniWorldCapture(world)
    capture = _FlakyCapture(inner, fail_first=99)
    limits = LoopLimits(max_locate_retries=2)
    runner, backend, _, _ = _build_runner(world=world, capture=capture, limits=limits)
    result = runner.run(Coordinate.map_point(112, 120))
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert backend.presses == [], "定位持续失败时绝不能按键（硬约束 5）"
    assert capture.grabs == 3, f"应为 1 次 + 2 次重试，实际 {capture.grabs}"


def test_retry_never_adds_extra_key_presses() -> None:
    """重试只针对感知：按键次数必须与"每轮一次"严格一致。"""
    world = _MiniWorld(60, 120)
    inner = _MiniWorldCapture(world)
    capture = _FlakyCapture(inner, fail_first=1)
    runner, backend, _, _ = _build_runner(
        world=world, capture=capture, limits=LoopLimits(max_iterations=3)
    )
    runner.run(Coordinate.map_point(112, 120))
    assert len(backend.presses) <= 3, f"按键次数超限：{backend.presses}"


def test_zero_retries_preserves_old_behavior() -> None:
    """max_locate_retries=0 时必须退回旧行为（单帧失败立即停）。"""
    world = _MiniWorld(60, 120)
    inner = _MiniWorldCapture(world)
    capture = _FlakyCapture(inner, fail_first=1)
    limits = LoopLimits(max_locate_retries=0)
    runner, backend, _, _ = _build_runner(world=world, capture=capture, limits=limits)
    result = runner.run(Coordinate.map_point(112, 120))
    assert result.stop_reason.startswith(STOP_LOCATE_FAILED)
    assert capture.grabs == 1


def test_negative_retries_are_rejected() -> None:
    """重试次数不能为负。"""
    with pytest.raises(LoopError, match="max_locate_retries"):
        LoopLimits(max_locate_retries=-1)


def test_not_calibrated_is_not_retried() -> None:
    """未标定是配置问题，重试没有意义，必须立即停止。"""
    world = _MiniWorld(60, 120)
    inner = _MiniWorldCapture(world)
    capture = _FlakyCapture(inner, fail_first=0)
    runner, _, _, _ = _build_runner(
        world=world,
        capture=capture,
        mapper=UncalibratedMinimapMapper(),
    )
    result = runner.run(Coordinate.map_point(112, 120))
    assert result.stop_reason.startswith(STOP_NOT_CALIBRATED)
    assert capture.grabs == 0, "未标定时不该截图"