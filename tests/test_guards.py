"""安全守卫：F12 急停与失焦锁定。"""

from __future__ import annotations

import pytest

from input.backend import InputBackendLockedError, ScreenBounds
from input.guards import (
    EmergencyStopGuard,
    FocusGuard,
    SafetyGuards,
)
from input.software import SoftwareInputBackend


class SilentPdi:
    PAUSE = 0.1
    FAILSAFE = True

    def __init__(self) -> None:
        self.released: list[str] = []

    def keyDown(self, key: str) -> bool:  # noqa: N802
        return True

    def keyUp(self, key: str) -> bool:  # noqa: N802
        self.released.append(key)
        return True

    def moveTo(self, x: int, y: int, **kwargs: object) -> None:  # noqa: N802
        return None

    def click(  # noqa: N802
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        **_: object,
    ) -> None:
        return None


def _backend() -> SoftwareInputBackend:
    return SoftwareInputBackend(ScreenBounds(1920, 1080), module=SilentPdi())


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_f12_triggers_once_and_locks() -> None:
    backend = _backend()
    backend.press("right")
    pressed = iter([False, True, True, True])
    guard = EmergencyStopGuard(backend, is_pressed=lambda: next(pressed))

    assert guard.poll() is False
    assert guard.poll() is True
    assert backend.locked is True
    assert backend.pressed_keys == frozenset()
    # 粘性：即使 F12 已松开，仍保持触发状态。
    assert guard.poll() is True
    with pytest.raises(InputBackendLockedError):
        backend.press("right")


def test_emergency_reset_requires_confirmation() -> None:
    backend = _backend()
    guard = EmergencyStopGuard(backend, is_pressed=lambda: True)
    guard.poll()

    with pytest.raises(ValueError):
        guard.reset(confirmed=False)

    guard.reset(confirmed=True)
    assert guard.tripped is False
    assert backend.locked is False


def test_focus_loss_locks_and_does_not_auto_resume() -> None:
    backend = _backend()
    backend.press("left")
    clock = FakeClock()
    state = {"foreground": True}
    guard = FocusGuard(backend, lambda: state["foreground"], clock=clock)

    assert guard.poll() is False
    state["foreground"] = False
    clock.now += 0.25
    assert guard.poll() is True
    assert backend.locked is True
    assert backend.pressed_keys == frozenset()

    # 重获焦点：仍保持锁定，绝不自动恢复。
    state["foreground"] = True
    clock.now += 0.25
    assert guard.poll() is True
    assert backend.locked is True

    guard.reset(confirmed=True)
    assert backend.locked is False


def test_focus_guard_rate_limits_checks() -> None:
    backend = _backend()
    clock = FakeClock()
    calls: list[int] = []

    def is_foreground() -> bool:
        calls.append(1)
        return True

    guard = FocusGuard(backend, is_foreground, interval=0.2, clock=clock)
    assert guard.poll() is False
    assert guard.poll() is False  # 间隔不足，不重复查询
    assert len(calls) == 1
    clock.now += 0.2
    assert guard.poll() is False
    assert len(calls) == 2


def test_focus_guard_rejects_invalid_interval() -> None:
    backend = _backend()
    with pytest.raises(ValueError):
        FocusGuard(backend, lambda: True, interval=0.0)
    with pytest.raises(ValueError):
        FocusGuard(backend, lambda: True, interval=0.5)


def test_safety_guards_chain() -> None:
    backend = _backend()
    f12 = EmergencyStopGuard(backend, is_pressed=lambda: False)
    focus = FocusGuard(backend, lambda: False, clock=lambda: 100.0)
    chain = SafetyGuards(f12, focus)

    assert chain.poll() is True
    assert chain.tripped is True
    assert backend.locked is True
