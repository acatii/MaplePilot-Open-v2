"""手动小地图 ROI 测试：验证能绕开"白框检测失效"。

为什么需要这个功能
==================

2026-11-28 真机：老板的画面上，第一层白框检测完全失效
（MinimapFrameNotFound: 左上象限内没有可信的白色矩形）。

根因是检测器要求**白框 + 深色内部**两个条件同时成立，
而私服/不同分辨率/不同 UI 主题下这个前提可能根本不成立。

解决方案：让用户手动框一次，优先级高于一切自动检测。
依据 AI3 参考实现 MinimapTracker.set_manual_inner_box（tracker.py:226）。
"""
from __future__ import annotations

import numpy as np
import pytest

from capture.provider import Frame
from perception.self_locator import (
    MIN_MANUAL_WINDOW_SIDE,
    MinimapFrameNotFound,
    MinimapPipeline,
    SelfLocatorError,
    _validate_manual_window,
)


def _frame(bgr: np.ndarray) -> Frame:
    """把数组包成 Frame（find_marker 需要 Frame 而不是裸数组）。"""
    return Frame(data=bgr, source="test", captured_at=0.0)


def _blank_frame(width: int = 800, height: int = 600) -> np.ndarray:
    """纯黑画面：**没有任何白框**，自动检测必然失败。"""
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_auto_detection_fails_on_blank_frame() -> None:
    """前提确认：没有白框时自动检测确实失败（这是老板遇到的情况）。"""
    pipeline = MinimapPipeline()
    with pytest.raises(MinimapFrameNotFound):
        pipeline.lock(_blank_frame())


def test_manual_window_bypasses_white_detection() -> None:
    """**核心**：给了手动窗口，纯黑画面也能锁定。"""
    pipeline = MinimapPipeline(manual_window=(12, 62, 134, 87))
    lock = pipeline.lock(_blank_frame())

    assert lock.window.left == 12
    assert lock.window.top == 62
    assert lock.window.width == 134
    assert lock.window.height == 87


def test_manual_window_content_equals_window() -> None:
    """手动框时，整个窗口就是内容区（用户框的就是他要读的区域）。"""
    pipeline = MinimapPipeline(manual_window=(10, 20, 100, 80))
    lock = pipeline.lock(_blank_frame())
    assert lock.content.left == lock.window.left
    assert lock.content.width == lock.window.width


def test_manual_window_out_of_bounds_raises() -> None:
    """分辨率变了要如实报错，不能拿旧框硬套（错误坐标比失败更危险）。"""
    pipeline = MinimapPipeline(manual_window=(700, 500, 200, 200))
    with pytest.raises(MinimapFrameNotFound, match="超出当前画面"):
        pipeline.lock(_blank_frame(width=800, height=600))


def test_manual_window_rejects_negative_coords() -> None:
    """负坐标在构造期就报错，不等到真机跑到一半。"""
    with pytest.raises(SelfLocatorError, match="不能为负"):
        MinimapPipeline(manual_window=(-5, 10, 100, 80))


def test_manual_window_rejects_too_small() -> None:
    """太小的框一定是填错了，构造期报错。"""
    with pytest.raises(SelfLocatorError, match="太小"):
        MinimapPipeline(manual_window=(10, 10, 5, 5))


def test_manual_window_rejects_wrong_length() -> None:
    """必须 4 个数字。"""
    with pytest.raises(SelfLocatorError, match="4 个整数"):
        MinimapPipeline(manual_window=(10, 10, 100))  # type: ignore[arg-type]


def test_validate_manual_window_normalizes_floats() -> None:
    """浮点输入要能规范成整数（用户可能从别处复制来小数）。"""
    assert _validate_manual_window((12.7, 62.2, 134.9, 87.1)) == (12, 62, 134, 87)


def test_validate_manual_window_none_passthrough() -> None:
    """None 表示不用手动框，应原样返回。"""
    assert _validate_manual_window(None) is None


def test_min_manual_side_is_sane() -> None:
    """最小边长要合理：小地图不会小于这个尺寸。"""
    assert MIN_MANUAL_WINDOW_SIDE >= 20


def test_manual_window_works_with_marker_detection() -> None:
    """手动框 + 框内画一个黄点 -> 应能定位到标记。"""
    frame = _blank_frame()
    # 在手动框内部画一个黄色圆点（小地图上的角色标记）。
    frame[62 + 40 : 62 + 50, 12 + 60 : 12 + 70] = (0, 255, 255)

    pipeline = MinimapPipeline(manual_window=(12, 62, 134, 87))
    wrapped = _frame(frame)
    lock = pipeline.lock(wrapped)
    marker = pipeline.find_marker(wrapped, lock)
    assert marker.confidence > 0.0
    # 黄点画在框内 (60..70, 40..50)，质心应落在附近（相对小地图内容区的像素）。
    assert 55 <= marker.px <= 75
    assert 35 <= marker.py <= 55
