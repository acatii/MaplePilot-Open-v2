"""阶段 2：safety validator 单元测试。

覆盖验收要求：
- kill switch 触发后所有输入停止；
- 越界输入被拦截；
- 速率限制生效。
"""

from __future__ import annotations

import pytest

from input.backend import ScreenBounds
from input.software import SoftwareInputBackend
from safety.validator import (
    ACTION_CLICK,
    ACTION_MOVE,
    ACTION_PRESS,
    ACTION_RELEASE,
    ACTION_STOP,
    FORBIDDEN_KEYS,
    InputAction,
    RateLimitConfig,
    SafetyValidator,
    SafetyViolation,
)


class _FakeClock:
    """可手动推进的假时钟，避免测试依赖真实时间。"""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeDirectInput:
    PAUSE = 0.1

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def keyDown(self, key):  # noqa: N802
        self.calls.append(("keyDown", (key,)))
        return True

    def keyUp(self, key):  # noqa: N802
        self.calls.append(("keyUp", (key,)))
        return True

    def moveTo(self, x, y, **kwargs):  # noqa: N802
        self.calls.append(("moveTo", (x, y)))

    def click(self, x=None, y=None, button="left", **kwargs):
        self.calls.append(("click", (x, y, button)))


@pytest.fixture()
def clock() -> _FakeClock:
    return _FakeClock()


@pytest.fixture()
def backend() -> SoftwareInputBackend:
    return SoftwareInputBackend(ScreenBounds(1920, 1080), module=_FakeDirectInput())


@pytest.fixture()
def validator(clock: _FakeClock) -> SafetyValidator:
    return SafetyValidator(bounds=ScreenBounds(1920, 1080), clock=clock)


def test_kill_switch_stops_bound_backend(
    validator: SafetyValidator, backend: SoftwareInputBackend
) -> None:
    """验收门：kill switch 触发后所有输入停止（后端被 stop）。"""
    validator.bind_backend(backend)
    backend.press("a")
    validator.engage_kill_switch("测试触发")
    assert validator.kill_switch_engaged is True
    assert validator.kill_switch_reason == "测试触发"
    assert backend.stopped is True


def test_kill_switch_blocks_all_actions(validator: SafetyValidator) -> None:
    """kill switch 触发后 press/release/move/click 全部被拦截。"""
    validator.engage_kill_switch("emergency")
    actions = [
        InputAction(kind=ACTION_PRESS, key="a"),
        InputAction(kind=ACTION_RELEASE, key="a"),
        InputAction(kind=ACTION_MOVE, x=10, y=10),
        InputAction(kind=ACTION_CLICK, x=10, y=10, button="left"),
    ]
    for action in actions:
        result = validator.check(action)
        assert result.allowed is False
        assert "kill switch" in result.reason
        with pytest.raises(SafetyViolation):
            validator.enforce(action)


def test_stop_action_allowed_even_after_kill_switch(validator: SafetyValidator) -> None:
    """停止动作永远放行，保证 kill switch 之后仍能收尾。"""
    validator.engage_kill_switch("emergency")
    assert validator.check(InputAction(kind=ACTION_STOP)).allowed is True


def test_kill_switch_release_restores_check(validator: SafetyValidator) -> None:
    validator.engage_kill_switch("emergency")
    validator.release_kill_switch()
    assert validator.check(InputAction(kind=ACTION_PRESS, key="a")).allowed is True


def test_out_of_bounds_move_blocked(validator: SafetyValidator) -> None:
    """越界输入被拦截。"""
    for x, y in ((1920, 100), (-1, 10), (10, 1080), (99999, 1)):
        result = validator.check(InputAction(kind=ACTION_MOVE, x=x, y=y))
        assert result.allowed is False
        assert "越界" in result.reason
        with pytest.raises(SafetyViolation):
            validator.enforce(InputAction(kind=ACTION_MOVE, x=x, y=y))


def test_out_of_bounds_click_blocked(validator: SafetyValidator) -> None:
    result = validator.check(InputAction(kind=ACTION_CLICK, x=5000, y=5000))
    assert result.allowed is False


def test_missing_coordinates_blocked(validator: SafetyValidator) -> None:
    result = validator.check(InputAction(kind=ACTION_MOVE, x=None, y=None))
    assert result.allowed is False


def test_forbidden_keys_blocked(validator: SafetyValidator) -> None:
    """禁止输入白名单：系统键无论配置如何都拒绝。"""
    for key in sorted(FORBIDDEN_KEYS):
        result = validator.check(InputAction(kind=ACTION_PRESS, key=key))
        assert result.allowed is False
        assert "禁止输入" in result.reason


def test_key_outside_whitelist_blocked(validator: SafetyValidator) -> None:
    result = validator.check(InputAction(kind=ACTION_PRESS, key="printscreen"))
    assert result.allowed is False
    assert "白名单" in result.reason


def test_empty_key_blocked(validator: SafetyValidator) -> None:
    assert validator.check(InputAction(kind=ACTION_PRESS, key="")).allowed is False
    assert validator.check(InputAction(kind=ACTION_PRESS, key=None)).allowed is False


def test_unknown_button_blocked(validator: SafetyValidator) -> None:
    result = validator.check(InputAction(kind=ACTION_CLICK, x=10, y=10, button="trackpad"))
    assert result.allowed is False


def test_unknown_action_blocked(validator: SafetyValidator) -> None:
    result = validator.check(InputAction(kind="teleport"))
    assert result.allowed is False


def test_rate_limit_enforced(clock: _FakeClock) -> None:
    """验收门：速率限制生效——窗口内超出上限即拦截，窗口滑过后恢复。"""
    validator = SafetyValidator(
        bounds=ScreenBounds(1920, 1080),
        rate_limit=RateLimitConfig(max_events=5, window_seconds=1.0),
        clock=clock,
    )
    for _ in range(5):
        assert validator.check(InputAction(kind=ACTION_MOVE, x=10, y=10)).allowed is True

    blocked = validator.check(InputAction(kind=ACTION_MOVE, x=10, y=10))
    assert blocked.allowed is False
    assert "速率限制" in blocked.reason
    with pytest.raises(SafetyViolation):
        validator.enforce(InputAction(kind=ACTION_MOVE, x=10, y=10))

    clock.advance(1.5)
    assert validator.check(InputAction(kind=ACTION_MOVE, x=10, y=10)).allowed is True


def test_rate_limit_window_is_sliding(clock: _FakeClock) -> None:
    """滑动窗口：旧事件移出窗口后逐个释放额度。"""
    validator = SafetyValidator(
        bounds=ScreenBounds(1920, 1080),
        rate_limit=RateLimitConfig(max_events=2, window_seconds=1.0),
        clock=clock,
    )
    validator.check(InputAction(kind=ACTION_MOVE, x=1, y=1))
    clock.advance(0.5)
    validator.check(InputAction(kind=ACTION_MOVE, x=1, y=1))
    clock.advance(0.6)  # 第一条已滑出窗口
    assert validator.check(InputAction(kind=ACTION_MOVE, x=1, y=1)).allowed is True
    assert validator.check(InputAction(kind=ACTION_MOVE, x=1, y=1)).allowed is False


def test_rate_limit_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        RateLimitConfig(max_events=0)
    with pytest.raises(ValueError):
        RateLimitConfig(window_seconds=0.0)


def test_validator_allows_normal_action(validator: SafetyValidator) -> None:
    result = validator.enforce(InputAction(kind=ACTION_PRESS, key="Space"))
    assert result.allowed is True
