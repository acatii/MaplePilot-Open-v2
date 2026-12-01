"""锁定时按键拦截：急停/失焦后不允许再有任何输入漏出去。"""

from __future__ import annotations

import pytest

from input.backend import (
    InputBackendLockedError,
    InputBackendStoppedError,
    ScreenBounds,
)
from input.software import SoftwareInputBackend


class OrderedPdi:
    """记录调用顺序，并在 keyUp 时回读后端 locked 状态。"""

    PAUSE = 0.1
    FAILSAFE = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []
        self.owner: SoftwareInputBackend | None = None

    def keyDown(self, key: str) -> bool:  # noqa: N802 - 与被替换的库 API 同名
        locked = bool(self.owner and self.owner.locked)
        self.calls.append(("keyDown", key, locked))
        return True

    def keyUp(self, key: str) -> bool:  # noqa: N802
        locked = bool(self.owner and self.owner.locked)
        self.calls.append(("keyUp", key, locked))
        return True

    def moveTo(self, x: int, y: int, **kwargs: object) -> None:  # noqa: N802
        self.calls.append(("moveTo", f"{x},{y}", bool(self.owner and self.owner.locked)))

    def click(  # noqa: N802
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        **_: object,
    ) -> None:
        self.calls.append(("click", button, bool(self.owner and self.owner.locked)))


@pytest.fixture()
def pdi() -> OrderedPdi:
    return OrderedPdi()


@pytest.fixture()
def backend(pdi: OrderedPdi) -> SoftwareInputBackend:
    created = SoftwareInputBackend(ScreenBounds(1920, 1080), module=pdi)
    pdi.owner = created
    return created


def test_lock_releases_pressed_keys_after_flag_set(
    backend: SoftwareInputBackend,
    pdi: OrderedPdi,
) -> None:
    """lock() 必须先把 locked 置 True，再释放按键（顺序不能反）。"""
    backend.press("right")
    backend.press("alt")
    assert backend.pressed_keys == frozenset({"right", "alt"})

    backend.lock()

    assert backend.locked is True
    assert backend.pressed_keys == frozenset()
    releases = [call for call in pdi.calls if call[0] == "keyUp"]
    assert {call[1] for call in releases} == {"alt", "right"}
    assert all(call[2] is True for call in releases), "释放按键时 locked 必须已经为 True"


def test_locked_backend_rejects_every_input(backend: SoftwareInputBackend, pdi: OrderedPdi) -> None:
    """锁定后 press/release/move/click 全部拒绝，且不会触达底层。"""
    backend.lock()
    before = len(pdi.calls)

    with pytest.raises(InputBackendLockedError):
        backend.press("right")
    with pytest.raises(InputBackendLockedError):
        backend.release("right")
    with pytest.raises(InputBackendLockedError):
        backend.move(100, 100)
    with pytest.raises(InputBackendLockedError):
        backend.click(100, 100)

    assert len(pdi.calls) == before, "锁定期间不得产生任何底层调用"


def test_unlock_restores_input(backend: SoftwareInputBackend, pdi: OrderedPdi) -> None:
    """人工解锁后恢复输入能力。"""
    backend.lock()
    backend.unlock()

    backend.press("left")
    assert ("keyDown", "left", False) in pdi.calls
    assert backend.pressed_keys == frozenset({"left"})


def test_stop_still_wins_over_lock(backend: SoftwareInputBackend) -> None:
    """stop 是终态：即使先 lock，stop 后仍然是 Stopped 而不是 Locked。"""
    backend.lock()
    backend.stop()
    assert backend.stopped is True
    with pytest.raises(InputBackendStoppedError):
        backend.press("right")
