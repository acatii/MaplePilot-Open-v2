"""MaplePilot capture 包：截图与窗口：Mock / Real 双 Provider + DPI + 跨分辨率 ROI。

阶段 3 实现 CaptureProvider 抽象 + Mock / Windows 两种实现；不含识别与决策。
硬约束与禁止事项见 README.md 与 项目简报.md。
"""

from __future__ import annotations

from capture.mock import MockCaptureProvider
from capture.provider import (
    CAPTURE_SOURCE_MOCK,
    CAPTURE_SOURCE_WINDOWS,
    CaptureError,
    CaptureNotAvailableError,
    CaptureProvider,
    CaptureRoiError,
    DpiInfo,
    Frame,
    Roi,
    WindowInfo,
)
from capture.windows import (
    DEFAULT_WINDOW_TITLES,
    WindowsCaptureProvider,
    find_window_by_title,
    find_window_by_titles,
    is_available,
    is_capturable_window,
    list_capturable_windows,
    title_matches,
)

__all__ = [
    "CAPTURE_SOURCE_MOCK",
    "CAPTURE_SOURCE_WINDOWS",
    "DEFAULT_WINDOW_TITLES",
    "CaptureError",
    "CaptureNotAvailableError",
    "CaptureProvider",
    "CaptureRoiError",
    "DpiInfo",
    "Frame",
    "MockCaptureProvider",
    "Roi",
    "WindowInfo",
    "WindowsCaptureProvider",
    "find_window_by_title",
    "find_window_by_titles",
    "is_available",
    "is_capturable_window",
    "list_capturable_windows",
    "title_matches",
]
