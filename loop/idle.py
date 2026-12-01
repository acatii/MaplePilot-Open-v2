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

#: 发呆被打断后的清怪冷却区间（秒）。
#: 被打断说明附近很可能还有残留怪 / 伤害源，此时再发呆等于站着挨打，
#: 因此强制先清怪 45~60 秒，之后才允许再次发呆。
COMBAT_CLEAR_COOLDOWN_RANGE: tuple[float, float] = (45.0, 60.0)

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
        self._cooldown_until = 0.0

    @property
    def cooldown_until(self) -> float:
        """发呆冷却到期时刻（单调时钟）；0 表示从未被打断。"""
        return self._cooldown_until

    def can_idle(
        self,
        *,
        on_ground: bool,
        mobs_in_view: bool,
        combat_free_seconds: float,
        refresh_peak: bool = False,
        boss_map: bool = False,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """返回 (是否可发呆, 原因)。

        ``now`` 用于检查「被打断后的清怪冷却」；不传时跳过该项检查
        （仅供纯单元测试使用，生产路径必须传）。
        """
        if now is not None and now < self._cooldown_until:
            return False, "post_interrupt_cooldown"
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
        sources: Iterable[InterruptSource],
        refresh_peak: bool = False,
        boss_map: bool = False,
        seconds_range: tuple[float, float] = DEFAULT_IDLE_RANGE,
    ) -> IdleResult:
        """尝试发呆；不能发呆时立即返回。

        ``sources`` 必填且不能为空：发呆期间必须能被 F12 / 失焦 / 低血打断，
        空列表直接报错，不允许静默退化成阻塞 sleep。
        """
        source_tuple = tuple(sources)
        if not source_tuple:
            raise ValueError("发呆必须至少挂一个中断源（F12 / 失焦 / 低血），不允许空 sources")
        allowed, reason = self.can_idle(
            on_ground=on_ground,
            mobs_in_view=mobs_in_view,
            combat_free_seconds=combat_free_seconds,
            refresh_peak=refresh_peak,
            boss_map=boss_map,
            now=self._clock(),
        )
        if not allowed:
            return IdleResult(idled=False, reason=reason)

        low, high = seconds_range
        if low <= 0 or high < low:
            raise ValueError(f"发呆时长区间非法：{seconds_range}")
        seconds = self._rng.uniform(low, high)
        started = self._clock()

        interrupted = self._wait(seconds, sources=source_tuple)
        elapsed = max(self._clock() - started, 0.0)

        if interrupted is None:
            return IdleResult(idled=True, idle_seconds=elapsed, reason="completed")

        # 任何打断都说明周围不安全：起算 45~60 秒清怪冷却。
        self._cooldown_until = self._clock() + self._rng.uniform(
            *COMBAT_CLEAR_COOLDOWN_RANGE
        )
        LOGGER.info(
            "发呆被 %s 打断，清怪冷却至 %.1fs，期间不再发呆",
            interrupted,
            self._cooldown_until,
        )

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
            self._wait(startle, sources=source_tuple)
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
