"""可中断等待的行为与原子睡眠上限。"""

from __future__ import annotations

import threading

import pytest

from core.timing import (
    MAX_ATOMIC_SLEEP,
    InterruptFlag,
    InterruptReason,
    wait_interruptible,
)


class FakeClock:
    """可注入时钟：sleep 会推进时间，便于无真实等待地测试。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _NeverTrip:
    """永不触发的中断源：仅用于满足「sources 必填」约束。"""

    def poll(self) -> InterruptReason | None:
        return None


def test_completes_without_interrupt() -> None:
    clock = FakeClock()
    reason = wait_interruptible(
        0.21, sources=[_NeverTrip()], clock=clock.monotonic, sleeper=clock.sleep
    )

    assert reason is None
    assert clock.sleeps, "应当发生短睡眠"
    assert all(duration <= MAX_ATOMIC_SLEEP for duration in clock.sleeps), (
        f"单次 sleep 不得超过 {MAX_ATOMIC_SLEEP}s：{clock.sleeps}"
    )
    assert sum(clock.sleeps) == pytest.approx(0.21)


@pytest.mark.parametrize(
    "reason",
    [
        InterruptReason.EMERGENCY_STOP,
        InterruptReason.FOCUS_LOST,
        InterruptReason.DAMAGED,
        InterruptReason.LOW_HP,
    ],
)
def test_interrupts_immediately(reason: InterruptReason) -> None:
    clock = FakeClock()
    flag = InterruptFlag()
    flag.trip(reason)

    result = wait_interruptible(5.0, sources=[flag], clock=clock.monotonic, sleeper=clock.sleep)

    assert result is reason
    assert clock.sleeps == [], "已触发的中断不应再睡任何时间"


def test_interrupts_mid_wait() -> None:
    clock = FakeClock()
    flag = InterruptFlag()

    class TripAfterOneSleep:
        def poll(self) -> InterruptReason | None:
            return flag.poll()

    # 第一次轮询为空，睡一次后由外部触发。
    original_sleep = clock.sleep

    def sleep_and_trip(seconds: float) -> None:
        original_sleep(seconds)
        flag.trip(InterruptReason.DAMAGED)

    result = wait_interruptible(
        1.0,
        sources=[TripAfterOneSleep()],
        clock=clock.monotonic,
        sleeper=sleep_and_trip,
    )

    assert result is InterruptReason.DAMAGED
    assert len(clock.sleeps) == 1


def test_cancel_event_aborts() -> None:
    clock = FakeClock()
    cancel = threading.Event()
    cancel.set()

    result = wait_interruptible(
        1.0, sources=[_NeverTrip()], cancel=cancel, clock=clock.monotonic, sleeper=clock.sleep
    )
    assert result is InterruptReason.CANCELLED
    assert clock.sleeps == []


def test_rejects_unsafe_tick() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError):
        wait_interruptible(
            1.0, sources=[_NeverTrip()], tick=0.0, clock=clock.monotonic, sleeper=clock.sleep
        )
    with pytest.raises(ValueError):
        wait_interruptible(
            1.0, sources=[_NeverTrip()], tick=0.2, clock=clock.monotonic, sleeper=clock.sleep
        )


def test_zero_and_negative_duration() -> None:
    clock = FakeClock()
    assert (
        wait_interruptible(
            0.0, sources=[_NeverTrip()], clock=clock.monotonic, sleeper=clock.sleep
        )
        is None
    )
    assert clock.sleeps == []

    with pytest.raises(ValueError):
        wait_interruptible(
            -0.1, sources=[_NeverTrip()], clock=clock.monotonic, sleeper=clock.sleep
        )


def test_empty_sources_is_rejected() -> None:
    """**安全门禁**：空 sources 必须报错，绝不能退化成普通 sleep。"""
    clock = FakeClock()
    with pytest.raises(ValueError, match="sources 不能为空"):
        wait_interruptible(1.0, sources=[], clock=clock.monotonic, sleeper=clock.sleep)
    assert clock.sleeps == [], "报错时不应发生任何睡眠"
