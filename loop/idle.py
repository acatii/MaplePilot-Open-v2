"""可中断的发呆控制器。

为什么发呆必须可中断
====================
发呆是拟人化的一部分：长时间机械式连续刷怪很容易被识别。但发呆期间如果
来了怪、被打了、或者玩家按了 F12，必须**立刻**醒过来，不能傻等 3 秒。

因此本模块只允许通过 ``core.timing.wait_interruptible`` 等待，绝不 import
``time.sleep``。受惊反应（被打断后的短暂僵直）同样走可中断等待。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from behavior import RandomSource
from core.timing import InterruptReason, InterruptSource, wait_interruptible

LOGGER = logging.getLogger(__name__)

#: 发呆时长区间（秒）。
DEFAULT_IDLE_RANGE: tuple[float, float] = (1.0, 3.0)

#: 受惊僵直区间（秒）。只用于表现层，不参与任何决策。
STARTLE_RANGE: tuple[float, float] = (0.2, 0.35)

#: 判定「可以发呆」所需的脱战时长（秒）。
MIN_COMBAT_FREE_SECONDS: float = 1.5

#: 这些中断原因出现时，禁止受惊僵直，必须立即交还控制权。
_URGENT_REASONS = frozenset(
    {
        InterruptReason.EMERGENCY_STOP,
        InterruptReason.FOCUS_LOST,
        InterruptReason.LOW_HP,
        InterruptReason.CANCELLED,
    }
)


@dataclass(frozen=True, slots=True)
class IdleResult:
    """一次发呆尝试的结果。"""

    idled: bool
    interrupted_by: InterruptReason | None = None
    idle_seconds: float = 0.0
    startle_seconds: float = 0.0
    reason: str = ""


class IdleController:
    """决定「现在能不能发呆」并执行可中断发呆。"""

    def __init__(
        self,
        *,
        rng: RandomSource | None = None,
        wait: Callable[..., InterruptReason | None] = wait_interruptible,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # 默认随机源开启，拟人化默认生效，不提供 debug 跳过开关。
        self._rng = rng if rng is not None else RandomSource()
        self._wait = wait
        self._clock = clock

    def can_idle(
        self,
        *,
        on_ground: bool,
        mobs_in_view: bool,
        combat_free_seconds: float,
        refresh_peak: bool = False,
        boss_map: bool = False,
    ) -> tuple[bool, str]:
        """返回 (是否可发呆, 原因)。"""
        if not on_ground:
            return False, "not_on_ground"
        if mobs_in_view:
            return False, "mob_in_view"
        if boss_map:
            return False, "boss_map"
        if refresh_peak:
            return False, "refresh_peak"
        if combat_free_seconds < MIN_COMBAT_FREE_SECONDS:
            return False, "combat_recent"
        return True, "ok"

    def idle(
        self,
        *,
        on_ground: bool,
        mobs_in_view: bool,
        combat_free_seconds: float,
        sources: Iterable[InterruptSource] = (),
        refresh_peak: bool = False,
        boss_map: bool = False,
        seconds_range: tuple[float, float] = DEFAULT_IDLE_RANGE,
    ) -> IdleResult:
        """尝试发呆；不能发呆时立即返回。"""
        allowed, reason = self.can_idle(
            on_ground=on_ground,
            mobs_in_view=mobs_in_view,
            combat_free_seconds=combat_free_seconds,
            refresh_peak=refresh_peak,
            boss_map=boss_map,
        )
        if not allowed:
            return IdleResult(idled=False, reason=reason)

        low, high = seconds_range
        if low <= 0 or high < low:
            raise ValueError(f"发呆时长区间非法：{seconds_range}")
        seconds = self._rng.uniform(low, high)
        started = self._clock()

        interrupted = self._wait(seconds, sources=sources)
        elapsed = max(self._clock() - started, 0.0)

        if interrupted is None:
            return IdleResult(idled=True, idle_seconds=elapsed, reason="completed")
        if interrupted in _URGENT_REASONS:
            return IdleResult(
                idled=True,
                interrupted_by=interrupted,
                idle_seconds=elapsed,
                reason="urgent_interrupt",
            )
        if interrupted is InterruptReason.DAMAGED:
            # 受惊反应：先僵直一下再恢复，僵直同样可被 F12/低血打断。
            startle = self._rng.uniform(*STARTLE_RANGE)
            self._wait(startle, sources=sources)
            return IdleResult(
                idled=True,
                interrupted_by=interrupted,
                idle_seconds=elapsed,
                startle_seconds=startle,
                reason="startled",
            )
        return IdleResult(
            idled=True,
            interrupted_by=interrupted,
            idle_seconds=elapsed,
            reason="interrupted",
        )
