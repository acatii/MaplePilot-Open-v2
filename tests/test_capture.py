"""capture 包单元测试：Mock Provider 全链路 + ROI / DPI / 窗口几何校验。"""

from __future__ import annotations

import numpy as np
import pytest

from capture.mock import MockCaptureProvider
from capture.provider import (
    CAPTURE_SOURCE_MOCK,
    CaptureError,
    CaptureProvider,
    CaptureRoiError,
    DpiInfo,
    Frame,
    Roi,
    WindowInfo,
)
from capture.windows import WindowsCaptureProvider, is_available


@pytest.fixture()
def provider() -> MockCaptureProvider:
    return MockCaptureProvider(width=320, height=180)


def test_mock_provider_is_capture_provider(provider: MockCaptureProvider) -> None:
    """Mock 必须是 CaptureProvider 子类（Provider 抽象是唯一入口）。"""
    assert isinstance(provider, CaptureProvider)
    assert provider.name == CAPTURE_SOURCE_MOCK


def test_mock_grab_returns_valid_frame(provider: MockCaptureProvider) -> None:
    """Mock 截图产出结构正确的帧。"""
    frame = provider.grab()
    assert isinstance(frame, Frame)
    assert frame.data.shape == (180, 320, 3)
    assert frame.data.dtype == np.uint8
    assert frame.width == 320
    assert frame.height == 180
    assert frame.channels == 3
    assert frame.source == CAPTURE_SOURCE_MOCK
    assert frame.captured_at > 0


def test_mock_grab_is_deterministic(provider: MockCaptureProvider) -> None:
    """同一 Provider 的合成图案必须确定（不依赖随机数）。"""
    first = provider.grab().data
    second = provider.grab().data
    assert np.array_equal(first, second)


def test_mock_frame_is_not_blank(provider: MockCaptureProvider) -> None:
    """合成图案必须真的有内容，避免测试假通过。"""
    frame = provider.grab()
    assert frame.data.min() != frame.data.max()
    assert frame.data.std() > 0


def test_grab_with_roi_crops_exact_region(provider: MockCaptureProvider) -> None:
    """ROI 裁剪结果必须与手工切片逐像素一致。"""
    full = provider.grab()
    roi = Roi(left=40, top=20, width=100, height=60)
    cropped = provider.grab(roi)
    expected = full.data[20:80, 40:140]
    assert cropped.data.shape == (60, 100, 3)
    assert np.array_equal(cropped.data, expected)


def test_roi_out_of_bounds_rejected(provider: MockCaptureProvider) -> None:
    """ROI 超出帧必须抛 CaptureRoiError，不得静默裁剪。"""
    with pytest.raises(CaptureRoiError):
        provider.grab(Roi(left=0, top=0, width=400, height=10))
    with pytest.raises(CaptureRoiError):
        provider.grab(Roi(left=0, top=0, width=10, height=200))
    with pytest.raises(CaptureRoiError):
        provider.grab(Roi(left=310, top=0, width=20, height=10))


def test_roi_rejects_bad_arguments() -> None:
    """ROI 参数必须严格校验（含 bool 冒充整数）。"""
    for kwargs in (
        {"left": 0, "top": 0, "width": 0, "height": 10},
        {"left": 0, "top": 0, "width": -5, "height": 10},
        {"left": -1, "top": 0, "width": 10, "height": 10},
        {"left": 0, "top": 0, "width": 10.5, "height": 10},
        {"left": 0, "top": 0, "width": True, "height": 10},
    ):
        with pytest.raises(CaptureRoiError):
            Roi(**kwargs)


def test_frame_rejects_bad_shape() -> None:
    """帧结构校验：非三通道 / 非 uint8 都要拒绝。"""
    with pytest.raises(CaptureError):
        Frame(data=np.zeros((10, 10), dtype=np.uint8), source="x", captured_at=1.0)
    with pytest.raises(CaptureError):
        Frame(data=np.zeros((10, 10, 4), dtype=np.uint8), source="x", captured_at=1.0)
    with pytest.raises(CaptureError):
        Frame(data=np.zeros((10, 10, 3), dtype=np.float32), source="x", captured_at=1.0)


def test_window_info_from_mock(provider: MockCaptureProvider) -> None:
    """Mock 窗口几何信息完整。"""
    info = provider.window_info()
    assert isinstance(info, WindowInfo)
    assert info.title == "YOUR_CLIENT_TITLE"
    assert info.hwnd is None
    assert info.width == 320
    assert info.height == 180
    assert info.visible is True


def test_dpi_from_mock_default_is_one() -> None:
    """默认 DPI 缩放为 1.0（96 DPI）。"""
    provider = MockCaptureProvider(width=100, height=100)
    dpi = provider.dpi()
    assert isinstance(dpi, DpiInfo)
    assert dpi.scale == 1.0
    assert dpi.dpi == 96


def test_dpi_scaled_provider_maps_coordinates() -> None:
    """125% 缩放下逻辑/物理坐标换算必须正确。"""
    provider = MockCaptureProvider(width=100, height=100, dpi_scale=1.25)
    dpi = provider.dpi()
    assert dpi.scale == 1.25
    assert dpi.dpi == 120
    assert dpi.logical_to_physical(100) == 125
    assert dpi.physical_to_logical(125) == 100
    assert dpi.logical_to_physical(0) == 0


def test_dpi_rejects_non_integer_coordinate() -> None:
    """DPI 坐标换算不接受非整数。"""
    dpi = MockCaptureProvider().dpi()
    with pytest.raises(CaptureError):
        dpi.logical_to_physical(1.5)  # type: ignore[arg-type]


def test_mock_rejects_bad_constructor_arguments() -> None:
    """构造参数非法必须显式抛错。"""
    with pytest.raises(CaptureError):
        MockCaptureProvider(width=0, height=100)
    with pytest.raises(CaptureError):
        MockCaptureProvider(width=100, height=-1)
    with pytest.raises(CaptureError):
        MockCaptureProvider(dpi_scale=0.0)


def test_mock_frame_count_limit() -> None:
    """取帧上限用于测试异常路径。"""
    provider = MockCaptureProvider(width=64, height=64, frame_count=2)
    provider.grab()
    provider.grab()
    with pytest.raises(CaptureError):
        provider.grab()


def test_windows_provider_matches_platform() -> None:
    """Windows Provider 的可用性必须与平台一致；非 Windows 上实例化必须明确报错。"""
    import sys

    assert is_available() == (sys.platform == "win32")
    if sys.platform != "win32":
        with pytest.raises(Exception) as exc_info:
            WindowsCaptureProvider(window_title="YOUR_CLIENT_TITLE")
        assert "Windows" in str(exc_info.value)


def test_provider_context_manager_closes() -> None:
    """Provider 支持 with 语法并在退出时释放资源。"""
    with MockCaptureProvider(width=64, height=64) as provider:
        assert provider.grab().width == 64
    provider.close()


def test_dpi_awareness_is_idempotent() -> None:
    """DPI 感知每进程只能设一次；重复调用必须仍然返回 True（真幂等）。"""
    import sys

    from capture.windows import _current_dpi_awareness, enable_dpi_awareness

    if sys.platform != "win32":
        pytest.skip("DPI 感知仅 Windows 有意义")
    first = enable_dpi_awareness()
    second = enable_dpi_awareness()
    third = enable_dpi_awareness()
    assert first is True
    assert second is True
    assert third is True
    assert _current_dpi_awareness() not in (None, 0), "进程必须真的处于 DPI 感知状态"


@pytest.mark.windows_smoke
@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows 专用冒烟")
def test_windows_real_gdi_capture_pipeline() -> None:
    """真实 GDI 截图链路冒烟：绑定真实客户端窗口并校验帧内容。

    窗口识别依据是**标题必须包含 "YOUR_CLIENT_TITLE"**（见 DEFAULT_WINDOW_TITLES 的注释）：
    客户端标题带实时帧率后缀 'YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]'，精确/前缀匹配都会失效。

    客户端未运行时**明确跳过**，绝不退化为任意窗口。
    历史 BUG（已修复）：候选里曾带 "MaplePilot"，于是本机绑到了
    'MaplePilot - 文件资源管理器'（class=CabinetWClass）并"通过"——
    它证明的是资源管理器能截图，不是游戏截图链路可用，属于假阳性。
    """
    from capture.windows import (
        DEFAULT_WINDOW_TITLES,
        WindowsCaptureProvider,
        find_window_by_titles,
        is_available,
        is_capturable_window,
        list_capturable_windows,
        title_matches,
    )

    if not is_available():
        pytest.skip("Windows Provider 不可用")
    candidates = DEFAULT_WINDOW_TITLES
    hwnd = find_window_by_titles(candidates)
    if hwnd is None:
        # YOUR_CLIENT_TITLE未运行：明确跳过，而不是退化为任意窗口。
        # 本机实测「任意窗口」的窗口 DC BitBlt 全为全黑帧（桌面 DC 正常），
        # 退化成任意窗口只会得到假失败；真实验收必须在客户端运行时执行。
        others = list_capturable_windows()
        pytest.skip(
            f"YOUR_CLIENT_TITLE未运行，无法验证真实截图链路"
            f"（候选：{list(candidates)}；本机另有 {len(others)} 个可截图窗口但均非目标）"
        )
    # 曾经候选 'MaplePilot' 命中最小化的 TRAE CN（rect=-32000,-32000），
    # BitBlt 取到全黑帧、std=0.0，直接让下面的「不应全空白」断言失败。
    assert is_capturable_window(hwnd), "冒烟不得绑定最小化/移出屏幕的窗口"
    with WindowsCaptureProvider(candidates) as provider:
        info = provider.window_info()
        dpi = provider.dpi()
        frame = provider.grab()
        # 双保险：绑到的窗口标题必须真的含 YOUR_CLIENT_TITLE，防止匹配逻辑将来被放宽。
        # 这一条是本轮修「假阳性」的核心断言：绑定到资源管理器时必须在这里失败。
        assert title_matches(provider.title, "YOUR_CLIENT_TITLE"), (
            f"冒烟绑到了非目标窗口：{provider.title!r}"
        )
        assert info.width > 0 and info.height > 0
        assert info.hwnd is not None
        assert info.title, "WindowInfo.title 必须是实际窗口标题，不能是候选关键字"
        assert dpi.scale > 0
        assert frame.data.shape == (info.height, info.width, 3)
        assert frame.data.dtype == np.uint8
        assert frame.source == "windows"
        assert int(frame.data.std()) > 0, "真实窗口截图不应是全空白"
        roi_w = min(64, frame.width)
        roi_h = min(32, frame.height)
        roi = provider.grab(Roi(left=0, top=0, width=roi_w, height=roi_h))
        assert roi.width == roi_w
        assert roi.height == roi_h


def test_title_matches_accepts_dynamic_fps_suffix() -> None:
    """窗口识别必须容忍标题里的实时帧率后缀（跨平台纯函数测试）。

    客户端标题实测为 'YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]'，方括号里的毫秒数每帧都在变，
    精确匹配必然失败；"包含 YOUR_CLIENT_TITLE" 才是稳定依据。
    """
    from capture.windows import title_matches

    for title in (
        "YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]",
        "YOUR_CLIENT_TITLE-V1.33 (1.33.25) [999ms]",
        "YOUR_CLIENT_TITLE",
        "your_client_title-1.33 [7ms]",
        "[12ms] YOUR_CLIENT_TITLE-V1.33",  # 关键字不在开头也必须命中
    ):
        assert title_matches(title, "YOUR_CLIENT_TITLE"), f"应识别为游戏窗口：{title!r}"


def test_title_matches_rejects_lookalike_windows() -> None:
    """回归测试（假阳性）：资源管理器 / 编辑器之类的窗口绝不能被当成游戏窗口。

    历史 BUG：候选列表里带 "MaplePilot"，前缀匹配命中了
    'MaplePilot - 文件资源管理器'，冒烟测试因此"通过"但什么都没验证。
    """
    from capture.windows import title_matches

    for title in (
        "MaplePilot - 文件资源管理器",
        "MaplePilot - TRAE CN",
        "MapleStory Worlds-楓星",
        "ChronoHelper_v1.0.4",
        "",
    ):
        assert not title_matches(title, "YOUR_CLIENT_TITLE"), f"不应识别为游戏窗口：{title!r}"


def test_window_selection_prefers_largest_client_area(monkeypatch) -> None:
    """同一关键字命中多个窗口时，必须选客户区最大的（游戏本体 vs 启动器）。

    实测本机同时存在 'YOUR_CLIENT_TITLE-V1.33 (1.33.27) [33ms]'（1280x720）与
    'YOUR_CLIENT_TITLE 启动器'（980x640），两者标题都含 YOUR_CLIENT_TITLE。
    EnumWindows 顺序取决于 Z 序，只取第一个会绑错窗口。
    """
    import capture.windows as win

    fake = {
        100: "YOUR_CLIENT_TITLE 启动器",
        200: "YOUR_CLIENT_TITLE-V1.33 (1.33.27) [33ms]",
    }
    monkeypatch.setattr(win, "_IS_WINDOWS", True)
    monkeypatch.setattr(win, "_window_title", lambda hwnd: fake.get(hwnd, ""))
    monkeypatch.setattr(win, "is_capturable_window", lambda hwnd: hwnd in fake)
    # 启动器枚举在前，但面积更小
    monkeypatch.setattr(win, "_client_area", lambda hwnd: 980 * 640 if hwnd == 100 else 1280 * 720)
    # 故意把启动器排在枚举结果前面：只取第一个就会绑错窗口
    monkeypatch.setattr(win, "_enumerate_top_level_hwnds", lambda: [100, 200])
    assert win.find_window_by_title("YOUR_CLIENT_TITLE") == 200


def test_default_window_titles_is_your_client_title_only() -> None:
    """默认候选必须只有 "YOUR_CLIENT_TITLE"。

    这不是"少配了几个候选"，而是防假阳性的**契约**：任何泛化候选
    （YOUR_CLIENT_TITLE / MaplePilot / maps）都会让冒烟绑到无关窗口。
    """
    from capture.windows import DEFAULT_WINDOW_TITLES

    assert DEFAULT_WINDOW_TITLES == ("YOUR_CLIENT_TITLE",), DEFAULT_WINDOW_TITLES


def test_no_recognition_or_decision_inside_capture() -> None:
    """capture 包只取帧，不得引用 perception / decision 的识别与决策接口。"""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "capture"
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for banned in ("from perception", "import perception", "from decision", "import decision"):
            if banned in text:
                offenders.append(f"{path.name}: {banned}")
    assert offenders == [], offenders
