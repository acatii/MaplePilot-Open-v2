"""capture 包：截图与窗口 Provider 抽象。

阶段 3 只做「取帧 + 窗口几何 + DPI 查询」三件事，不做任何识别或决策。
硬约束见 README.md 与 项目简报.md。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Final

import numpy as np

#: 帧来源标识，perception 输出的 Detection.source 会带上它。
CAPTURE_SOURCE_MOCK: Final[str] = "mock"
CAPTURE_SOURCE_WINDOWS: Final[str] = "windows"

#: 帧固定为 8 位三通道 RGB（模型与后续模板匹配都按这个约定）。
FRAME_CHANNELS: Final[int] = 3


class CaptureError(RuntimeError):
    """截图失败。"""


class CaptureNotAvailableError(CaptureError):
    """当前平台或环境不支持该 Provider（例如非 Windows 用 windows 后端）。"""


class CaptureRoiError(CaptureError):
    """ROI 参数非法或超出帧范围。"""


def _is_int(value: object) -> bool:
    """严格整数判定（bool 不算整数，避免 True/False 被当作 0/1 坐标）。"""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Roi:
    """截图感兴趣区域，单位为像素，原点在帧左上角。"""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        for name, value in (
            ("left", self.left),
            ("top", self.top),
            ("width", self.width),
            ("height", self.height),
        ):
            if not _is_int(value):
                raise CaptureRoiError(f"ROI 的 {name} 必须是整数：{value!r}")
        if self.width <= 0 or self.height <= 0:
            raise CaptureRoiError(f"ROI 宽高必须为正：{self.width}x{self.height}")
        if self.left < 0 or self.top < 0:
            raise CaptureRoiError(f"ROI 原点不能为负：({self.left}, {self.top})")

    def validate_within(self, frame_width: int, frame_height: int) -> None:
        """校验 ROI 完整落在帧内。"""
        if self.left + self.width > frame_width or self.top + self.height > frame_height:
            raise CaptureRoiError(
                f"ROI 越界：{self} 超出帧 {frame_width}x{frame_height}"
            )


@dataclass(frozen=True)
class Frame:
    """一帧截图。data 为 (height, width, 3) 的 uint8 RGB 数组。"""

    data: np.ndarray
    source: str
    captured_at: float

    def __post_init__(self) -> None:
        array = np.asarray(self.data)
        if array.ndim != 3 or array.shape[2] != FRAME_CHANNELS:
            raise CaptureError(
                f"帧必须是 (h, w, {FRAME_CHANNELS}) 三维数组，实际 {array.shape}"
            )
        if array.dtype != np.uint8:
            raise CaptureError(f"帧必须是 uint8，实际 {array.dtype}")
        if array.shape[0] <= 0 or array.shape[1] <= 0:
            raise CaptureError(f"帧尺寸非法：{array.shape}")
        object.__setattr__(self, "data", array)

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def channels(self) -> int:
        return int(self.data.shape[2])

    def crop(self, roi: Roi | None) -> Frame:
        """按 ROI 裁剪出新帧（ROI 为空时返回自身）。"""
        if roi is None:
            return self
        roi.validate_within(self.width, self.height)
        patch = self.data[roi.top : roi.top + roi.height, roi.left : roi.left + roi.width]
        return Frame(data=patch.copy(), source=self.source, captured_at=self.captured_at)


@dataclass(frozen=True)
class WindowInfo:
    """目标窗口几何信息。hwnd 为 None 表示该 Provider 没有真实窗口句柄。"""

    title: str
    hwnd: int | None
    left: int
    top: int
    width: int
    height: int
    visible: bool
    source: str

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise CaptureError(f"窗口尺寸非法：{self.width}x{self.height}")


@dataclass(frozen=True)
class DpiInfo:
    """DPI 信息。scale 为逻辑像素到物理像素的缩放系数（96 DPI 时为 1.0）。"""

    scale: float
    dpi: int
    aware: bool
    source: str

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise CaptureError(f"DPI 缩放系数必须为正：{self.scale}")

    def logical_to_physical(self, value: int) -> int:
        """逻辑坐标转物理坐标（截图用的是物理像素）。"""
        if not _is_int(value):
            raise CaptureError(f"坐标必须是整数：{value!r}")
        return int(round(value * self.scale))

    def physical_to_logical(self, value: int) -> int:
        """物理坐标转逻辑坐标（给窗口管理/点击定位用）。"""
        if not _is_int(value):
            raise CaptureError(f"坐标必须是整数：{value!r}")
        return int(round(value / self.scale))


class CaptureProvider(ABC):
    """截图 Provider 抽象。实现必须只取帧，不做识别。"""

    #: Provider 名称，写入 Frame.source。
    name: str = "base"

    @abstractmethod
    def grab(self, roi: Roi | None = None) -> Frame:
        """截取一帧；roi 为空表示整帧。"""

    @abstractmethod
    def window_info(self) -> WindowInfo:
        """返回目标窗口几何信息。"""

    @abstractmethod
    def dpi(self) -> DpiInfo:
        """返回目标窗口所在显示器的 DPI 信息。"""

    def close(self) -> None:
        """释放资源；默认无操作，便于 Mock 与测试。"""
        return None

    def __enter__(self) -> CaptureProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _now(self) -> float:
        """统一时间戳来源，便于测试注入。"""
        return time.monotonic()
