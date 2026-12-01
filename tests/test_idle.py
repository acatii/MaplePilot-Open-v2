"""发呆控制器：可中断、受惊反应、绝不阻塞。"""

from __future__ import annotations

import pytest

from core.timing import InterruptReason
from loop.idle import IdleController


class FakeRng:
    def __init__(self, value: float = 2.0) -> None:
        self.value = value
        self.uniform_calls: list[tuple[float, float]] = []

    def uniform(self, low: float, high: float) -> float:
        self.uniform_calls.append((low, high))
        return min(max(self.value, low), high)


class RecordingWait:
    def __init__(self, results: list[InterruptReason | None]) -> None:
        self.results = list(results)
        self.calls: list[tuple[float, tuple]] = []

    def __call__(self, seconds: float, *, sources=()):  # type: ignore[no-untyped-def]
        self.calls.append((seconds, tuple(sources)))
        return self.results.pop(0) if self.results else None


class _Source:
    """永不触发的中断源：满足「sources 必填且非空」约束。"""

    def poll(self) -> InterruptReason | None:
        return None


class FakeClock:
    """可注入时钟。"""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


def _eligible(**overrides: object) -> dict:
    params: dict = {
        "on_ground": True,
        "mobs_in_view": False,
        "combat_free_seconds": 5.0,
    }
    params.update(overrides)
    return params


def test_cannot_idle_when_mobs_visible() -> None:
    wait = RecordingWait([])
    controller = IdleController(rng=FakeRng(), wait=wait)
    result = controller.idle(**_eligible(mobs_in_view=True), sources=[_Source()])
    assert result.idled is False
    assert result.reason == "mob_in_view"
    assert wait.calls == []


def test_cannot_idle_when_combat_recent() -> None:
    controller = IdleController(rng=FakeRng(), wait=RecordingWait([]))
    result = controller.idle(**_eligible(combat_free_seconds=0.2), sources=[_Source()])
    assert result.idled is False
    assert result.reason == "combat_recent"


def test_completed_idle_uses_single_wait() -> None:
    wait = RecordingWait([None])
    controller = IdleController(rng=FakeRng(2.0), wait=wait)

    result = controller.idle(**_eligible(), sources=[_Source()])

    assert result.idled is True
    assert result.reason == "completed"
    assert wait.calls[0][0] == pytest.approx(2.0)


def test_damage_triggers_startle() -> None:
    wait = RecordingWait([InterruptReason.DAMAGED, None])
    controller = IdleController(rng=FakeRng(2.0), wait=wait)

    result = controller.idle(**_eligible(), sources=[_Source()])

    assert result.reason == "startled"
    assert 0.2 <= result.startle_seconds <= 0.35
    assert len(wait.calls) == 2
    assert 0.2 <= wait.calls[1][0] <= 0.35


def test_low_hp_interrupt_is_immediate_without_startle() -> None:
    wait = RecordingWait([InterruptReason.LOW_HP])
    controller = IdleController(rng=FakeRng(2.0), wait=wait)

    result = controller.idle(**_eligible(), sources=[_Source()])

    assert result.interrupted_by is InterruptReason.LOW_HP
    assert result.startle_seconds == 0.0
    assert len(wait.calls) == 1


def test_invalid_idle_range_rejected() -> None:
    controller = IdleController(rng=FakeRng(), wait=RecordingWait([]))
    with pytest.raises(ValueError):
        controller.idle(**_eligible(), sources=[_Source()], seconds_range=(3.0, 1.0))


def test_interrupt_starts_combat_clear_cooldown() -> None:
    """发呆被打断后，45~60 秒内禁止再次发呆（先清怪）。"""
    clock = FakeClock()
    wait = RecordingWait([InterruptReason.DAMAGED, None])
    controller = IdleController(rng=FakeRng(2.0), wait=wait, clock=clock.monotonic)

    result = controller.idle(**_eligible(), sources=[_Source()])

    assert result.reason == "startled"
    assert controller.cooldown_until > 0.0
    allowed, reason = controller.can_idle(**_eligible(), now=clock.monotonic())
    assert allowed is False and reason == "post_interrupt_cooldown"
    # 冷却到期后恢复可发呆。
    later = controller.cooldown_until + 0.1
    allowed_later, _ = controller.can_idle(**_eligible(), now=later)
    assert allowed_later is True


def test_empty_sources_is_rejected() -> None:
    """发呆必须挂中断源，空列表直接报错。"""
    controller = IdleController(rng=FakeRng(), wait=RecordingWait([]))
    with pytest.raises(ValueError, match="中断源"):
        controller.idle(**_eligible(), sources=[])
