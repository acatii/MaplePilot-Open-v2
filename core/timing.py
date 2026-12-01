"""可中断等待：业务层所有超过 50ms 的等待都必须走这里。

为什么需要
==========
直接 `time.sleep(8.0)` 会让进程在 8 秒内完全失去响应：F12 急停按了没用、
窗口失焦了还在按键、血量见底了还在原地发呆。这些在真机上都是事故。

本模块把「等待」拆成若干个不超过 50ms 的短睡眠，每次醒来都检查中断源：

1. F12 全局急停
2. 窗口失焦
3. 受击事件
4. 血量低于危险线
5. 调用方传入的取消事件（线程退出用）

50ms 是硬上限：60fps 下约 3 帧，是「还来得及响应」的极限。
`tick` 默认 20ms，既能及时响应，又不会把 CPU 打满。
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from collections.abc import Callable, Iterable
from typing import Protocol

LOGGER = logging.getLogger(__name__)

#: 单次原生 sleep 的硬上限（秒）。超过它的等待必须拆成多段并轮询中断源。
MAX_ATOMIC_SLEEP: float = 0.05


class InterruptReason(enum.StrEnum):
    """等待被中断的原因。"""

    EMERGENCY_STOP = "emergency_stop"
    FOCUS_LOST = "focus_lost"
    DAMAGED = "damaged"
    LOW_HP = "low_hp"
    CANCELLED = "cancelled"


class InterruptSource(Protocol):
    """任何能回答「现在要不要中断」的对象。"""

    def poll(self) -> InterruptReason | None:
        """返回中断原因；无需中断时返回 None。"""


class InterruptFlag:
    """线程安全的一次性中断标志（粘性，需显式 clear）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reason: InterruptReason | None = None

    @property
    def reason(self) -> InterruptReason | None:
        """当前中断原因；未触发时为 None。"""
        return self._reason

    def trip(self, reason: InterruptReason) -> None:
        """触发中断；已经触发过则保留第一个原因。"""
        with self._lock:
            if self._reason is None:
                self._reason = reason

    def clear(self) -> None:
        """清除中断（只允许在人工确认后调用）。"""
        with self._lock:
            self._reason = None

    def poll(self) -> InterruptReason | None:
        """实现 InterruptSource 协议。"""
        return self._reason


def _poll_sources(sources: Iterable[InterruptSource]) -> InterruptReason | None:
    """按顺序轮询中断源，返回第一个命中的原因。"""
    for source in sources:
        reason = source.poll()
        if reason is not None:
            return reason
    return None


def wait_interruptible(
    seconds: float,
    *,
    sources: Iterable[InterruptSource],
    cancel: threading.Event | None = None,
    tick: float = 0.02,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> InterruptReason | None:
    """等待 ``seconds`` 秒，期间可被中断源或取消事件打断。

    ``sources`` 是**必填**参数：空列表直接报错，绝不允许退化成普通 sleep。
    宁可让调用方显式承认「我没有中断源」，也不要静默失去急停能力。

    返回 None 表示完整等完；返回 ``InterruptReason`` 表示被提前打断。
    ``clock`` / ``sleeper`` 仅用于测试注入；生产环境保持默认值即可。
    """
    if seconds < 0:
        raise ValueError(f"等待时长不能为负：{seconds}")
    if tick <= 0 or tick > MAX_ATOMIC_SLEEP:
        raise ValueError(f"tick 必须落在 (0, {MAX_ATOMIC_SLEEP}]：{tick}")

    source_tuple = tuple(sources)
    if not source_tuple:
        LOGGER.warning("wait_interruptible 收到空 sources，拒绝退化为普通 sleep")
        raise ValueError(
            "sources 不能为空：所有业务等待必须至少挂一个中断源（F12 / 失焦 / 低血）"
        )

    if cancel is not None and cancel.is_set():
        return InterruptReason.CANCELLED

    reason = _poll_sources(source_tuple)
    if reason is not None:
        return reason

    deadline = clock() + seconds
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return None
        if cancel is not None and cancel.is_set():
            return InterruptReason.CANCELLED
        reason = _poll_sources(source_tuple)
        if reason is not None:
            return reason
        sleeper(min(remaining, tick))
