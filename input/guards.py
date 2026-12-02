"""输入安全守卫：F12 全局急停 + 窗口失焦自动松键。

为什么放在 input 包
==================
两个守卫都要调用 ``InputBackend.lock()``，而 ``lock()`` 是输入层的原子操作。
放在别的包会让「先锁后松」的顺序暴露给业务层，容易写反。

设计要求（来自 V3.3 §五）
========================
- F12 是**系统级**热键：不依赖游戏窗口焦点，按了就停。
- 触发后 ``locked=True`` + 释放全部按键，**粘性**，不自恢复，需人工确认。
- 失焦检测周期 ≤ 200ms；失焦立即锁定并释放，重获焦点后**不自动恢复**。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from .backend import InputBackend

LOGGER = logging.getLogger(__name__)

#: F12 的虚拟键码。
VK_F12: int = 0x7B

#: F9 的虚拟键码（《边玩边录地图生成器》的开始/结束键，避开 F12 急停）。
VK_F9: int = 0x78

#: 失焦检测周期上限（秒）。V3.3 要求 ≤ 0.2s。
MAX_FOCUS_CHECK_INTERVAL: float = 0.2


def key_pressed(vk: int) -> bool:
    """查询任意虚拟键是否处于按下状态（仅 Windows；其他平台恒为 False）。

    用 ``GetAsyncKeyState`` 而不是 RegisterHotKey：
    前者不依赖窗口焦点，也不需要消息循环，轮询即可，更符合本项目的
    「单线程主循环 + 定期 poll」结构。
    """
    try:
        import ctypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        return bool(user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except (OSError, AttributeError):
        return False


def f9_pressed() -> bool:
    """查询 F9（录图工具开始/结束键）是否按下。"""
    return key_pressed(VK_F9)


def _f12_pressed() -> bool:
    """查询 F12 是否处于按下状态（仅 Windows；其他平台恒为 False）。"""
    return key_pressed(VK_F12)


class EmergencyStopGuard:
    """F12 全局急停：按下后锁死后端，必须人工确认才能解除。"""

    def __init__(
        self,
        backend: InputBackend,
        *,
        is_pressed: Callable[[], bool] | None = None,
    ) -> None:
        self._backend = backend
        self._is_pressed = _f12_pressed if is_pressed is None else is_pressed
        self._tripped = False

    @property
    def tripped(self) -> bool:
        """是否已触发急停（粘性）。"""
        return self._tripped

    def poll(self) -> bool:
        """轮询一次；触发急停返回 True。"""
        if self._tripped:
            return True
        if not self._is_pressed():
            return False
        self._tripped = True
        # 顺序不可反：先锁，再松。
        self._backend.lock()
        LOGGER.warning("F12 急停触发：输入后端已锁定，需人工确认后解除")
        return True

    def reset(self, *, confirmed: bool) -> None:
        """人工确认后解除急停；未确认一律拒绝。"""
        if not confirmed:
            raise ValueError("急停解除必须显式 confirmed=True（防止误恢复）")
        self._tripped = False
        self._backend.unlock()
        LOGGER.info("急停已人工解除，输入后端恢复可用")


class FocusGuard:
    """窗口失焦保护：失焦立即锁定并松键，重获焦点后不自动恢复。"""

    def __init__(
        self,
        backend: InputBackend,
        is_foreground: Callable[[], bool],
        *,
        interval: float = MAX_FOCUS_CHECK_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval <= 0 or interval > MAX_FOCUS_CHECK_INTERVAL:
            raise ValueError(f"失焦检测周期必须落在 (0, {MAX_FOCUS_CHECK_INTERVAL}]：{interval}")
        self._backend = backend
        self._is_foreground = is_foreground
        self._interval = interval
        self._clock = clock
        self._last_check = float("-inf")
        self._lost = False

    @property
    def tripped(self) -> bool:
        """是否因失焦而锁定（粘性）。"""
        return self._lost

    def poll(self) -> bool:
        """按周期检查前台窗口；失焦返回 True。"""
        if self._lost:
            return True
        now = self._clock()
        if now - self._last_check < self._interval:
            return False
        self._last_check = now
        if self._is_foreground():
            return False
        self._lost = True
        self._backend.lock()
        LOGGER.warning("窗口失去焦点：输入已锁定并松键，重获焦点后不会自动恢复")
        return True

    def reset(self, *, confirmed: bool) -> None:
        """人工确认后解除失焦锁定。"""
        if not confirmed:
            raise ValueError("失焦解锁必须显式 confirmed=True")
        self._lost = False
        self._backend.unlock()
        LOGGER.info("失焦锁定已人工解除")


class SafetyGuards:
    """把多个守卫串成一个 poll 入口，任一触发即视为不安全。"""

    def __init__(self, *guards: EmergencyStopGuard | FocusGuard) -> None:
        if not guards:
            raise ValueError("SafetyGuards 至少需要一个守卫")
        self._guards = guards

    @property
    def tripped(self) -> bool:
        """任一守卫处于触发状态。"""
        return any(guard.tripped for guard in self._guards)

    def poll(self) -> bool:
        """依次轮询；任一触发返回 True（不短路，保证所有守卫都得到检查）。"""
        results = [guard.poll() for guard in self._guards]
        return any(results)
