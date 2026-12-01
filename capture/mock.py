"""Mock 截图 Provider：不依赖任何真实窗口，供单元测试与 CI 使用。

帧由确定性图案合成，不使用随机数（随机只允许出现在 behavior 层）。
"""

from __future__ import annotations

import numpy as np

from capture.provider import (
    CAPTURE_SOURCE_MOCK,
    CaptureError,
    CaptureProvider,
    DpiInfo,
    Frame,
    Roi,
    WindowInfo,
)


def _default_pattern(width: int, height: int) -> np.ndarray:
    """生成确定性测试图案。

    刻意采用非仿射的二次项（x*y）而不是纯线性斜坡：线性斜坡在任意窗口内
    归一化后完全相同，会让模板匹配的 NCC 恒为 1.0、无法区分位置。
    本图案保证不同窗口互不相同，模板匹配测试才有判别力。
    """
    ys, xs = np.mgrid[0:height, 0:width]
    value = (xs * 7 + ys * 13 + xs * ys) % 251
    value = value + ((ys % 32) == 0) * 30
    base = (value % 256).astype(np.uint8)
    return np.stack([base, base, base], axis=2)


class MockCaptureProvider(CaptureProvider):
    """可配置尺寸 / DPI / 窗口信息的 Mock Provider。"""

    name = CAPTURE_SOURCE_MOCK

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        *,
        window_title: str = "YOUR_CLIENT_TITLE",
        dpi_scale: float = 1.0,
        window_visible: bool = True,
        fixed_frame: np.ndarray | None = None,
        frame_count: int | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise CaptureError(f"Mock 帧尺寸非法：{width}x{height}")
        if dpi_scale <= 0:
            raise CaptureError(f"Mock DPI 缩放必须为正：{dpi_scale}")
        self._width = int(width)
        self._height = int(height)
        self._title = str(window_title)
        self._dpi_scale = float(dpi_scale)
        self._visible = bool(window_visible)
        self._fixed = None if fixed_frame is None else np.asarray(fixed_frame, dtype=np.uint8)
        self._limit = frame_count
        self._grabbed = 0

    @property
    def grabbed_count(self) -> int:
        """已取帧次数，便于测试断言。"""
        return self._grabbed

    def grab(self, roi: Roi | None = None) -> Frame:
        if self._limit is not None and self._grabbed >= self._limit:
            raise CaptureError(f"Mock 已达取帧上限 {self._limit}")
        if self._fixed is not None:
            data = self._fixed.copy()
        else:
            data = _default_pattern(self._width, self._height)
        self._grabbed += 1
        frame = Frame(data=data, source=self.name, captured_at=self._now())
        return frame.crop(roi)

    def window_info(self) -> WindowInfo:
        return WindowInfo(
            title=self._title,
            hwnd=None,
            left=0,
            top=0,
            width=self._width,
            height=self._height,
            visible=self._visible,
            source=self.name,
        )

    def dpi(self) -> DpiInfo:
        return DpiInfo(
            scale=self._dpi_scale,
            dpi=int(round(96 * self._dpi_scale)),
            aware=True,
            source=self.name,
        )
