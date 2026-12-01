"""Windows 截图 Provider：基于 ctypes 调用 Win32 GDI，不引入第三方截图库。

只在 Windows 上可用；非 Windows 平台可 import 本模块，但实例化会抛
CaptureNotAvailableError，保证 CI（Ubuntu）可以正常收集测试。
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Sequence
from ctypes import wintypes
from typing import Final

import numpy as np

from capture.provider import (
    CAPTURE_SOURCE_WINDOWS,
    CaptureError,
    CaptureNotAvailableError,
    CaptureProvider,
    DpiInfo,
    Frame,
    Roi,
    WindowInfo,
)

_IS_WINDOWS = sys.platform == "win32"

#: 逻辑 DPI 基准，Windows 默认 96 DPI 对应缩放 1.0。
_BASE_DPI = 96

_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_PW_RENDERFULLCONTENT = 0x00000002


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def _user32() -> ctypes.WinDLL:
    return ctypes.WinDLL("user32", use_last_error=True)


def _gdi32() -> ctypes.WinDLL:
    return ctypes.WinDLL("gdi32", use_last_error=True)


def is_available() -> bool:
    """当前环境是否可用（仅 Windows 返回 True）。"""
    return _IS_WINDOWS


def _require_windows() -> None:
    if not _IS_WINDOWS:
        raise CaptureNotAvailableError(
            f"WindowsCaptureProvider 只能在 Windows 上使用，当前平台 {sys.platform!r}"
        )


def _current_dpi_awareness() -> int | None:
    """查询进程当前 DPI 感知级别：0=UNAWARE, 1=SYSTEM, 2=PER_MONITOR；查不到返回 None。"""
    if not _IS_WINDOWS:
        return None
    try:
        value = ctypes.c_int(0)
        if _shcore().GetProcessDpiAwareness(None, ctypes.byref(value)) == 0:
            return int(value.value)
    except (AttributeError, OSError):
        pass
    try:
        # Windows 7 回退：IsProcessDPIAware 只区分 aware / unaware
        return 1 if _user32().IsProcessDPIAware() else 0
    except (AttributeError, OSError):
        return None


def enable_dpi_awareness() -> bool:
    """开启进程级 DPI 感知，返回进程最终是否处于感知状态。

    DPI 感知每个进程只能设置一次：重复调用时设置 API 会失败，
    因此必须先查询当前状态，已感知则直接返回 True（真正的幂等）。
    """
    if not _IS_WINDOWS:
        return False
    if _current_dpi_awareness() not in (None, 0):
        return True
    try:
        # Windows 10 1703+：PER_MONITOR_AWARE_V2
        ctx = ctypes.c_void_p(-4)
        if _user32().SetProcessDpiAwarenessContext(ctx):
            return True
    except (AttributeError, OSError):
        pass
    try:
        # Windows 8.1+：PROCESS_PER_MONITOR_DPI_AWARE
        if _shcore().SetProcessDpiAwareness(2) == 0:
            return True
    except (AttributeError, OSError):
        pass
    try:
        return bool(_user32().SetProcessDPIAware())
    except (AttributeError, OSError):
        return False


def _shcore() -> ctypes.WinDLL:
    return ctypes.WinDLL("shcore", use_last_error=True)


#: 最小化窗口的 GetWindowRect 会把窗口放到这个坐标（Windows 的约定哨兵值）。
_OFFSCREEN_SENTINEL = -32000

#: 默认候选窗口标题**关键字**（按优先级）。
#:
#: 为什么只认 "YOUR_CLIENT_TITLE"：实测客户端标题带**实时帧率后缀**，形如
#: 'YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]'，方括号里的数字每帧都在变，精确标题匹配
#: 必然失败；而 "YOUR_CLIENT_TITLE" 这一段是稳定的服务端标识，是当前唯一可靠的识别依据。
#:
#: 为什么不再保留 "YOUR_CLIENT_TITLE" / "MaplePilot" 这类泛化候选：它们会造成**假阳性**。
#: 实测踩坑：候选里带 "MaplePilot" 时，冒烟测试绑到了 'MaplePilot - 文件资源管理器'
#: 窗口（class=CabinetWClass）并"通过"了——它证明的不是游戏截图链路可用。
#: 需要别的标题时请由调用方显式传入，不要放宽默认值。
DEFAULT_WINDOW_TITLES: Final[tuple[str, ...]] = ("YOUR_CLIENT_TITLE",)


def _window_title(hwnd: int) -> str:
    """读取窗口标题文本；拿不到返回空串。"""
    user32 = _user32()
    length = int(user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def is_capturable_window(hwnd: int) -> bool:
    """窗口当前是否**真的**能截出有内容的帧。

    只判断 IsWindowVisible 是不够的：最小化的窗口 IsWindowVisible 仍为 True，
    但其客户区被系统移到 (-32000, -32000)，BitBlt 取到的是全黑帧。
    实测踩坑：'MaplePilot - TRAE CN' 最小化后可见=True、rect=(-32000,-32000,160,28)，
    取帧 std=0.0，直接让冒烟测试的「帧不应全空白」断言失败。
    因此这里显式拒绝最小化与移出屏幕的窗口。
    """
    user32 = _user32()
    if not user32.IsWindowVisible(hwnd):
        return False
    if user32.IsIconic(hwnd):
        return False
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    if rect.left <= _OFFSCREEN_SENTINEL or rect.top <= _OFFSCREEN_SENTINEL:
        return False
    return rect.right - rect.left > 0 and rect.bottom - rect.top > 0


def title_matches(window_title: str, keyword: str) -> bool:
    """窗口标题是否**包含**关键字（不区分大小写），而不是前缀匹配。

    为什么不用前缀匹配：客户端标题会随版本/帧率变化（'YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]'），
    前缀只对某一版成立；而关键字 "YOUR_CLIENT_TITLE" 在标题的任何位置都应被认出来。

    为什么不用后缀/精确匹配：方括号里的实时帧率每帧都在变，精确匹配必然失败。

    为什么不用窗口类名（MapleStoryClass）：实测该类名在其他 MapleStory 系客户端上也出现，
    而用户明确要求"标题中必须包含 YOUR_CLIENT_TITLE"作为唯一可靠依据。
    """
    if not keyword:
        return False
    return keyword.casefold() in window_title.casefold()


def _client_area(hwnd: int) -> int:
    """窗口客户区像素面积；取不到返回 0。仅用于同关键字窗口之间的择优。"""
    try:
        _left, _top, width, height = _window_rect(hwnd)
    except (CaptureError, OSError):
        return 0
    return max(width, 0) * max(height, 0)


def _enumerate_top_level_hwnds() -> list[int]:
    """枚举所有顶层窗口的 hwnd（不判可见性、不判标题）。

    单独抽出来是为了可测：ctypes 的 WinDLL 每次调用都会新建对象，
    直接在测试里 monkeypatch user32.EnumWindows 是无效的（打不上真实对象）。
    """
    _require_windows()
    user32 = _user32()
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _callback(hwnd: int, _lparam: int) -> bool:
        found.append(int(hwnd))
        return True

    user32.EnumWindows(_callback, 0)
    return found


def find_window_by_title(title: str) -> int | None:
    """按标题**关键字**查找**可截图**的顶层窗口，返回 hwnd 或 None。

    匹配到的窗口必须通过 is_capturable_window（可见、未最小化、在屏幕内），
    且标题必须包含该关键字（大小写不敏感，位置不限）。

    **同关键字多窗口时取客户区面积最大的那个。**
    实测本机同时存在两个含 "YOUR_CLIENT_TITLE" 的窗口：
      - 'YOUR_CLIENT_TITLE-V1.33 (1.33.27) [33ms]'  客户区 1280x720（游戏本体）
      - 'YOUR_CLIENT_TITLE 启动器'                    客户区  980x640（启动器）
    两者都满足"标题含 YOUR_CLIENT_TITLE"，仅靠关键字无法区分；而 EnumWindows 的枚举顺序
    取决于 Z 序（启动器在前台时它会先被枚举到），只取第一个会绑错窗口。
    面积择优是一个有依据的启发式：游戏画面必然比启动器窗口大。
    """
    _require_windows()
    found = [
        hwnd
        for hwnd in _enumerate_top_level_hwnds()
        if is_capturable_window(hwnd) and title_matches(_window_title(hwnd), title)
    ]
    if not found:
        return None
    return max(found, key=_client_area)


def find_window_by_titles(titles: Sequence[str]) -> int | None:
    """按候选标题关键字依次查找，返回第一个命中的可截图窗口 hwnd 或 None。"""
    for candidate in titles:
        hwnd = find_window_by_title(candidate)
        if hwnd is not None:
            return hwnd
    return None


def list_capturable_windows() -> list[tuple[int, str]]:
    """列出所有当前**可截图**的顶层窗口 (hwnd, 标题)，按窗口面积从大到小排序。

    仅用于真实链路冒烟：YOUR_CLIENT_TITLE未运行时，退化为「任意可截图窗口」以证明
    ctypes/GDI 链路本身可用。业务代码不应依赖它。
    """
    _require_windows()
    user32 = _user32()
    found: list[tuple[int, str, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _callback(hwnd: int, _lparam: int) -> bool:
        if not is_capturable_window(hwnd):
            return True
        title = _window_title(hwnd)
        if not title:
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        found.append((int(hwnd), title, (rect.right - rect.left) * (rect.bottom - rect.top)))
        return True

    user32.EnumWindows(_callback, 0)
    found.sort(key=lambda item: item[2], reverse=True)
    return [(hwnd, title) for hwnd, title, _area in found]


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    _require_windows()
    user32 = _user32()
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise CaptureError(f"GetClientRect 失败：hwnd={hwnd}")
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise CaptureError(f"ClientToScreen 失败：hwnd={hwnd}")
    return (
        int(origin.x),
        int(origin.y),
        int(rect.right - rect.left),
        int(rect.bottom - rect.top),
    )


def _window_dpi(hwnd: int) -> tuple[int, bool]:
    """返回 (dpi, 是否拿到了真实 DPI)。"""
    _require_windows()
    try:
        dpi = int(_user32().GetDpiForWindow(hwnd))
        if dpi > 0:
            return dpi, True
    except (AttributeError, OSError):
        pass
    try:
        hdc = _user32().GetDC(hwnd)
        if hdc:
            try:
                dpi = int(_gdi32().GetDeviceCaps(hdc, 88))  # LOGPIXELSX
            finally:
                _user32().ReleaseDC(hwnd, hdc)
            if dpi > 0:
                return dpi, True
    except (AttributeError, OSError):
        pass
    return _BASE_DPI, False


class WindowsCaptureProvider(CaptureProvider):
    """Windows 窗口截图 Provider（GDI BitBlt）。"""

    name = CAPTURE_SOURCE_WINDOWS

    def __init__(
        self, window_title: str | Sequence[str] | None = None, *, dpi_aware: bool = True
    ) -> None:
        """构造 Provider 并绑定目标窗口。

        window_title 可以是单个标题关键字，也可以是一组候选关键字（按顺序取第一个命中）。
        匹配规则是「标题包含该关键字、不区分大小写」，因为客户端标题带实时帧率后缀，
        精确/前缀匹配都会失效；默认只认 DEFAULT_WINDOW_TITLES（即 "YOUR_CLIENT_TITLE"）。
        绑定的窗口必须可截图：最小化 / 移出屏幕的窗口会被跳过，避免取到全黑帧。
        """
        _require_windows()
        if window_title is None:
            titles: tuple[str, ...] = DEFAULT_WINDOW_TITLES
        elif isinstance(window_title, str):
            titles = (str(window_title),)
        else:
            titles = tuple(str(item) for item in window_title)
        if not titles:
            raise CaptureError("window_title 不能为空")
        self._titles = titles
        self._title = titles[0]
        self._dpi_aware = bool(dpi_aware)
        if self._dpi_aware:
            self._aware = enable_dpi_awareness()
        else:
            # 即使本实例不主动开启，也要如实反映进程当前感知状态。
            self._aware = _current_dpi_awareness() not in (None, 0)
        self._hwnd = find_window_by_titles(self._titles)
        if self._hwnd is None:
            raise CaptureNotAvailableError(
                f"未找到可截图的目标窗口（候选标题关键字：{list(self._titles)}）"
            )
        self._bound_title = _window_title(self._hwnd)

    @property
    def hwnd(self) -> int | None:
        return self._hwnd

    def grab(self, roi: Roi | None = None) -> Frame:
        if self._hwnd is None or not _user32().IsWindow(self._hwnd):
            self._hwnd = find_window_by_titles(self._titles)
            if self._hwnd is None:
                raise CaptureNotAvailableError(
                    f"窗口已消失（候选标题关键字：{list(self._titles)}）"
                )
            self._bound_title = _window_title(self._hwnd)
        if not is_capturable_window(self._hwnd):
            raise CaptureError(
                f"窗口当前不可截图（最小化或移出屏幕）：{self._bound_title!r}"
            )
        left, top, width, height = _window_rect(self._hwnd)
        if width <= 0 or height <= 0:
            raise CaptureError(f"窗口客户区为空：{width}x{height}")
        data = self._bitblt(self._hwnd, left, top, width, height)
        frame = Frame(data=data, source=self.name, captured_at=self._now())
        return frame.crop(roi)

    def _bitblt(self, hwnd: int, x: int, y: int, width: int, height: int) -> np.ndarray:
        r"""抓取窗口**客户区**像素。

        必须用 GetDC 而不是 GetWindowDC（2026-11-28 真机事故）
        ------------------------------------------------------

        `GetWindowDC` 返回的 DC 原点在**整个窗口**的左上角（含标题栏/边框），
        从这里 BitBlt(0, 0, ...) 截到的是"标题栏 + 客户区"，而不是纯客户区。

        实测该客户端：GetWindowRect=(3,6,1289,755)，GetClientRect=1280x720，
        非客户区偏移 dy=26（标题栏高度）。旧实现截出的 1280x720 图像里
        顶部 26 行是标题栏残影，底部 26 行是游戏状态栏被切掉——
        画面整体下移，小地图被压到更低的位置。

        `GetDC` 返回的是**客户区** DC，原点就是客户区左上角，无需偏移。
        这正是"截纯客户区"需要的语义。
        """
        user32 = _user32()
        gdi32 = _gdi32()
        window_dc = user32.GetDC(hwnd)
        if not window_dc:
            raise CaptureError(f"GetDC 失败：hwnd={hwnd}")
        mem_dc = gdi32.CreateCompatibleDC(window_dc)
        if not mem_dc:
            user32.ReleaseDC(hwnd, window_dc)
            raise CaptureError("CreateCompatibleDC 失败")
        bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
        if not bitmap:
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, window_dc)
            raise CaptureError("CreateCompatibleBitmap 失败")
        old = gdi32.SelectObject(mem_dc, bitmap)
        try:
            ok = gdi32.BitBlt(mem_dc, 0, 0, width, height, window_dc, 0, 0, _SRCCOPY)
            if not ok:
                ok = user32.PrintWindow(hwnd, mem_dc, _PW_RENDERFULLCONTENT)
            if not ok:
                raise CaptureError("BitBlt 与 PrintWindow 均失败")
            return self._read_bits(mem_dc, bitmap, width, height)
        finally:
            gdi32.SelectObject(mem_dc, old)
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, window_dc)

    def _read_bits(
        self, mem_dc: int, bitmap: int, width: int, height: int
    ) -> np.ndarray:
        gdi32 = _gdi32()
        info = _BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height  # 负数表示自上而下
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = _BI_RGB
        buffer = (ctypes.c_ubyte * (width * height * 4))()
        rows = gdi32.GetDIBits(
            mem_dc,
            bitmap,
            0,
            height,
            ctypes.byref(buffer),
            ctypes.byref(info),
            _DIB_RGB_COLORS,
        )
        if rows == 0:
            raise CaptureError("GetDIBits 失败")
        raw = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
        # GDI 返回 BGRA，这里转成 RGB 并丢弃 alpha。
        return raw[:, :, 2::-1].copy()

    @property
    def title(self) -> str:
        """实际绑定到的窗口标题（不是候选关键字）。"""
        return self._bound_title

    def window_info(self) -> WindowInfo:
        if self._hwnd is None:
            raise CaptureNotAvailableError(f"窗口未绑定（候选标题关键字：{list(self._titles)}）")
        left, top, width, height = _window_rect(self._hwnd)
        return WindowInfo(
            title=self._bound_title,
            hwnd=self._hwnd,
            left=left,
            top=top,
            width=width,
            height=height,
            visible=bool(_user32().IsWindowVisible(self._hwnd)),
            source=self.name,
        )

    def dpi(self) -> DpiInfo:
        if self._hwnd is None:
            raise CaptureNotAvailableError(f"窗口未绑定（候选标题关键字：{list(self._titles)}）")
        dpi, real = _window_dpi(self._hwnd)
        return DpiInfo(
            scale=dpi / float(_BASE_DPI),
            dpi=dpi,
            aware=self._aware and real,
            source=self.name,
        )

    def close(self) -> None:
        self._hwnd = None
