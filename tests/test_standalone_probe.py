"""scripts/standalone_input_probe.py 的离线单元测试。

这些测试**绝不触发真实输入**：
- 所有 Win32 令牌读取与前台窗口查询都被 monkeypatch 替换；
- 输入后端替换为内存假后端，只记录调用，不接触键鼠。

覆盖验收点：
- 完整性 SID 分类与前置判定的放行/拒绝分支；
- 区域比例换算在 1280x720 上等于历史实测像素区域；
- 动作计划恰好 1 步、right 键、0.45 秒，且同种子逐字节可复现；
- 相位相关位移估计的符号约定（内容右移 -> dx 为正）；
- 执行路径：恰好按一次、必定 stop、注入失败映射为退出码 9；
- 安全常量硬编码，命令行不得覆盖。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from capture.provider import Frame
from input.backend import InputBackend, InputInjectionError, ScreenBounds

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "standalone_input_probe.py"


def _load_probe():
    """按文件路径加载探针脚本模块（scripts/ 不是包，无法常规 import）。"""
    assert SCRIPT.is_file(), f"探针脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("standalone_input_probe", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    """加载一次的探针模块。"""
    return _load_probe()


class _FakeBackend(InputBackend):
    """内存假后端：只记录调用，绝不接触真实键鼠。"""

    def __init__(self, bounds: ScreenBounds, *, fail_press: bool = False) -> None:
        super().__init__(bounds)
        self.calls: list[tuple[str, object]] = []
        self.fail_press = fail_press

    def press(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        if self.fail_press:
            raise InputInjectionError("假后端模拟 UIPI 拦截")
        self.calls.append(("press", normalized))

    def release(self, key: str) -> None:
        self._assert_running()
        self.calls.append(("release", self._check_key(key)))

    def move(self, x: int, y: int) -> None:
        self._assert_running()
        self.calls.append(("move", (x, y)))

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._assert_running()
        self.calls.append(("click", (x, y, button)))

    def stop(self) -> None:
        self._mark_stopped()
        self.calls.append(("stop", None))


def _single_step(probe) -> list:
    """构造一个零延迟的单步计划（避免测试里真的 sleep 0.3 秒）。"""
    return [probe.Keystroke(key="right", delay_before=0.0, hold_duration=0.45, micro_pause=0.0)]


def _install(monkeypatch, probe, backend: _FakeBackend) -> None:
    """把脚本的装配入口替换成"只含假后端"的装配。

    脚本已改为走 loop.wiring.wire_runtime()（AGENTS.md 3.4），
    因此假件注入点也从 SoftwareInputBackend 移到 wire_runtime。
    """
    from input.key_state import KeyStateManager
    from safety.validator import SafetyValidator

    def factory(*args, **kwargs):
        validator = SafetyValidator(bounds=backend.bounds)
        validator.bind_backend(backend)
        return SimpleNamespace(
            backend=backend,
            validator=validator,
            key_state=KeyStateManager(backend),
            watchdog=None,
            config_source="test",
        )

    monkeypatch.setattr(probe, "wire_runtime", factory)


def test_integrity_sid_classification(probe) -> None:
    """完整性 SID 必须映射到标准级别名；未知 SID 原样返回而不是猜。"""
    assert probe.classify_integrity_sid("S-1-16-4096") == "Low"
    assert probe.classify_integrity_sid("S-1-16-12288") == "High"
    assert probe.classify_integrity_sid("S-1-16-16384") == "System"
    assert probe.classify_integrity_sid("S-1-16-0") == "Untrusted"
    assert probe.classify_integrity_sid("S-1-99-777") == "S-1-99-777"


def test_injectable_levels_exclude_low_and_medium(probe) -> None:
    """Low / Medium 不得出现在可注入级别里（YOUR_CLIENT_TITLE是 High）。"""
    assert "Low" not in probe.INJECTABLE_LEVELS
    assert "Medium" not in probe.INJECTABLE_LEVELS
    assert "High" in probe.INJECTABLE_LEVELS


def test_regions_match_measured_1280x720(probe) -> None:
    """比例区域在 1280x720 上必须精确等于历史实测像素区域。"""
    assert probe._region(probe.CHARACTER_REGION, 1280, 720) == (395, 500, 310, 400)
    assert probe._region(probe.BACKGROUND_REGION, 1280, 720) == (100, 650, 300, 1270)


def test_regions_scale_and_clamp_to_frame(probe) -> None:
    """区域随分辨率缩放，且始终夹在帧边界内（不会越界索引）。"""
    top, bottom, left, right = probe._region(probe.BACKGROUND_REGION, 1920, 1080)
    assert 0 <= top < bottom <= 1080
    assert 0 <= left < right <= 1920
    small = probe._region(probe.CHARACTER_REGION, 16, 16)
    assert 0 <= small[0] < small[1] <= 16
    assert 0 <= small[2] < small[3] <= 16


def test_build_plan_is_exactly_one_right_key_for_045_seconds(probe) -> None:
    """动作计划必须恰好 1 步、right 键、按住 0.45 秒（安全边界不可放宽）。"""
    plan = probe.build_plan()
    assert len(plan) == 1
    assert plan[0].key == "right"
    assert plan[0].hold_duration == 0.45
    assert plan[0].micro_pause == 0.0


def test_build_plan_is_byte_reproducible(probe) -> None:
    """固定种子下计划序列化必须逐字节一致（硬约束 4）。"""
    first = probe.plan_to_bytes(probe.build_plan())
    second = probe.plan_to_bytes(probe.build_plan())
    assert first == second


def test_safety_constants_are_hardcoded(probe) -> None:
    """安全常量是硬编码值，不接受外部覆盖。"""
    assert probe.KEY == "right"
    assert probe.HOLD_SECONDS == 0.45
    assert probe.MAX_ACTIONS == 1


def test_cli_does_not_expose_safety_overrides(probe) -> None:
    """命令行只允许改证据输出目录，不得暴露键名/时长/次数开关。"""
    args = probe._parse_args([])
    assert vars(args) == {"out": str(probe.ROOT / ".tmp" / "standalone_probe")}


def test_exit_codes_are_the_documented_values(probe) -> None:
    """退出码必须与文档一致：0 移动 / 4 未移动 / 9 注入被拒。"""
    assert probe.EXIT_MOVED == 0
    assert probe.EXIT_PRECONDITION == 2
    assert probe.EXIT_NO_WINDOW == 3
    assert probe.EXIT_NOT_MOVED == 4
    assert probe.EXIT_DETECTOR_UNRELIABLE == 5
    assert probe.EXIT_INJECTION_BLOCKED == 9


def test_precondition_rejects_low_integrity(probe, monkeypatch) -> None:
    """本进程为 Low 时必须抛前置失败（退出码 2），此时尚未按任何键。"""
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 3044)
    monkeypatch.setattr(
        probe, "read_token_integrity", lambda pid: ("S-1-16-4096", "Low")
    )
    with pytest.raises(probe.ProbeError) as caught:
        probe.check_precondition(66834)
    assert caught.value.exit_code == probe.EXIT_PRECONDITION
    assert "未达到 High" in str(caught.value)


def test_precondition_rejects_target_at_higher_integrity(probe, monkeypatch) -> None:
    """本进程 High 但目标窗口 System 时仍必须拒绝（UIPI 会丢弃事件）。"""
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 3044)
    monkeypatch.setattr(
        probe,
        "read_token_integrity",
        lambda pid: ("S-1-16-12288", "High") if pid == 0 else ("S-1-16-16384", "System"),
    )
    with pytest.raises(probe.ProbeError) as caught:
        probe.check_precondition(66834)
    assert caught.value.exit_code == probe.EXIT_PRECONDITION
    assert "高于本进程" in str(caught.value)


def test_precondition_accepts_equal_high_integrity(probe, monkeypatch) -> None:
    """本进程与目标窗口同为 High 时放行，并如实记录双方 SID。"""
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 3044)
    monkeypatch.setattr(
        probe,
        "read_token_integrity",
        lambda pid: ("S-1-16-12288", "High"),
    )
    facts = probe.check_precondition(66834)
    assert facts["agent_integrity"] == "High"
    assert facts["agent_integrity_sid"] == "S-1-16-12288"
    assert facts["game_integrity"] == "High"


def test_execute_action_refuses_when_not_foreground(probe, monkeypatch) -> None:
    """按键前发现目标窗口不是前台窗口时取消，且一次都不按。"""
    bounds = ScreenBounds(width=1280, height=720)
    backend = _FakeBackend(bounds)
    _install(monkeypatch, probe, backend)
    monkeypatch.setattr(probe, "is_foreground", lambda hwnd: False)
    report: dict[str, object] = {}
    with pytest.raises(probe.ProbeError) as caught:
        probe.execute_action(66834, bounds, _single_step(probe), report)
    assert caught.value.exit_code == probe.EXIT_NO_WINDOW
    assert backend.calls == [("stop", None)]
    assert report["actions_executed"] == 0


def test_execute_action_presses_exactly_once_then_stops(probe, monkeypatch) -> None:
    """正常路径：恰好一次 press + 一次 release，收尾必定 stop。"""
    bounds = ScreenBounds(width=1280, height=720)
    backend = _FakeBackend(bounds)
    _install(monkeypatch, probe, backend)
    monkeypatch.setattr(probe, "is_foreground", lambda hwnd: True)
    report: dict[str, object] = {}
    probe.execute_action(66834, bounds, _single_step(probe), report)
    assert backend.calls == [("press", "right"), ("release", "right"), ("stop", None)]
    assert report["actions_executed"] == 1
    assert report["backend_stopped"] is True
    assert backend.stopped is True


def test_execute_action_maps_injection_error_to_exit_9(probe, monkeypatch) -> None:
    """注入被系统拒绝时必须映射为退出码 9，且仍然 stop 收尾。"""
    bounds = ScreenBounds(width=1280, height=720)
    backend = _FakeBackend(bounds, fail_press=True)
    _install(monkeypatch, probe, backend)
    monkeypatch.setattr(probe, "is_foreground", lambda hwnd: True)
    report: dict[str, object] = {}
    with pytest.raises(probe.ProbeError) as caught:
        probe.execute_action(66834, bounds, _single_step(probe), report)
    assert caught.value.exit_code == probe.EXIT_INJECTION_BLOCKED
    assert report["actions_executed"] == 0
    assert report["backend_stopped"] is True
    assert "injection_error" in report


def test_estimate_shift_detects_rightward_content_shift(probe) -> None:
    """相位相关符号约定：内容右移 -> dx 为正；左移 -> dx 为负。"""
    rng = np.random.RandomState(20261104)
    base = rng.randint(0, 256, (720, 1280, 3)).astype(np.uint8)
    region = probe._region(probe.BACKGROUND_REGION, 1280, 720)

    def shifted(pixels: int) -> Frame:
        data = base.copy()
        if pixels > 0:
            data[:, pixels:] = base[:, :-pixels]
        else:
            data[:, :pixels] = base[:, -pixels:]
        return Frame(data=data, source="test", captured_at=0.0)

    before = Frame(data=base, source="test", captured_at=0.0)
    for pixels in (10, 20, 40, -20):
        dx, _dy, _peak = probe.estimate_shift(before, shifted(pixels), region)
        assert dx == pixels, f"内容位移 {pixels} 应被检出为 dx={pixels}，实际 {dx}"


def test_write_png_produces_valid_png_signature(probe) -> None:
    """证据截图必须是真的 PNG（标准库写出，不依赖图像库）。

    不用 pytest 的 tmp_path 夹具：本机沙箱下它在创建临时目录时会被拒绝（WinError 5），
    tests/test_perception.py 已记录同一问题。这里写到仓库内已存在的 `.tmp/` 子目录，
    用完即删。
    """
    out_dir = ROOT / ".tmp" / "standalone_probe_unit_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "evidence.png"
    try:
        probe.write_png(target, np.zeros((8, 8, 3), dtype=np.uint8))
        raw = target.read_bytes()
    finally:
        target.unlink(missing_ok=True)
        try:
            out_dir.rmdir()
        except OSError:
            pass
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert raw[-8:-4] == b"IEND"

class _FakeProvider:
    """内存假截图 Provider：绑定固定 hwnd，返回固定帧，绝不接触真实屏幕。"""

    name = "windows"

    def __init__(self, hwnd: int, frame: Frame) -> None:
        self.hwnd = hwnd
        self._frame = frame
        self.grabbed = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def grab(self, roi=None):
        self.grabbed += 1
        return self._frame

    def window_info(self):
        height, width, _ = self._frame.data.shape
        return probe_window_info(self._frame, self.hwnd)

    def dpi(self):
        raise AssertionError("探针不应查询 DPI")

    def close(self) -> None:
        return None


def probe_window_info(frame: Frame, hwnd: int):
    """构造 WindowInfo（避免测试里再 import 一次）。"""
    from capture.provider import WindowInfo

    return WindowInfo(
        title="fake",
        hwnd=hwnd,
        left=0,
        top=0,
        width=frame.width,
        height=frame.height,
        visible=True,
        source="windows",
    )


def test_run_probe_uses_the_same_hwnd_for_capture_and_input(probe, monkeypatch) -> None:
    """截图窗口与按键目标必须是同一个 hwnd（防止对 A 按键、截 B 的画面）。"""
    # 用 640x360 的合成帧：区域按比例换算，NCC 匹配计算量降一个量级。
    height, width = 360, 640
    rng = np.random.RandomState(11)
    data = rng.randint(40, 120, (height, width, 3)).astype(np.uint8)
    top, bottom, left, right = probe._region(probe.CHARACTER_REGION, width, height)
    data[top:bottom, left:right] = rng.randint(
        0, 256, (bottom - top, right - left, 3)
    ).astype(np.uint8)
    frame = Frame(data=data, source="windows", captured_at=0.0)

    provider = _FakeProvider(66834, frame)
    seen: dict[str, object] = {}

    monkeypatch.setattr(probe, "WindowsCaptureProvider", lambda: provider)
    def fake_check_precondition(hwnd: int) -> dict[str, object]:
        seen["pre"] = hwnd
        return {"agent_integrity": "High", "game_integrity": "High"}

    def fake_focus(hwnd: int) -> bool:
        seen["focus"] = hwnd
        return True

    monkeypatch.setattr(probe, "check_precondition", fake_check_precondition)
    monkeypatch.setattr(probe, "focus_window", fake_focus)
    # 把采集节奏压到零：本测试只关心 hwnd 一致性，不需要真的等 3 秒。
    monkeypatch.setattr(probe, "BASELINE_FRAMES", 2)
    monkeypatch.setattr(probe, "BASELINE_INTERVAL", 0.0)
    monkeypatch.setattr(probe, "POST_FRAMES", 2)
    monkeypatch.setattr(probe, "POST_INTERVAL", 0.0)

    def fake_execute(hwnd, bounds, plan, report) -> None:
        seen["input"] = hwnd
        report["actions_executed"] = 1
        report["backend_stopped"] = True

    monkeypatch.setattr(probe, "execute_action", fake_execute)

    out_dir = ROOT / ".tmp" / "standalone_probe_unit_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        code = probe._run_probe({}, out_dir)
    finally:
        for name in ("before.npy", "after.npy", "before.png", "after.png"):
            (out_dir / name).unlink(missing_ok=True)
        try:
            out_dir.rmdir()
        except OSError:
            pass

    assert seen["pre"] == 66834, "完整性判定必须针对被截图的窗口"
    assert seen["focus"] == 66834, "抢焦点必须针对被截图的窗口"
    assert seen["input"] == 66834, "按键必须打到被截图的同一个窗口"
    assert code == probe.EXIT_NOT_MOVED, "画面无位移时应返回 4"
