"""运行时护栏骨架：kill switch + 速率限制 + 禁止输入白名单。

阶段 2 只做校验与拦截，不含 confirmation（人工确认）与 audit（审计日志）——
那两项分别属于后续阶段。所有输入意图必须先经 SafetyValidator 放行。
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from input.backend import (
    CLICK_BUTTONS,
    DEFAULT_SUPPORTED_KEYS,
    InputBackend,
    InputBackendError,
    ScreenBounds,
)

LOGGER = logging.getLogger(__name__)

ACTION_PRESS = "press"
ACTION_RELEASE = "release"
ACTION_MOVE = "move"
ACTION_CLICK = "click"
ACTION_STOP = "stop"

SUPPORTED_ACTIONS: frozenset[str] = frozenset(
    {ACTION_PRESS, ACTION_RELEASE, ACTION_MOVE, ACTION_CLICK, ACTION_STOP}
)

#: 无论白名单如何配置都禁止的输入（系统级 / 退出组合键）。
FORBIDDEN_KEYS: frozenset[str] = frozenset({"win", "winleft", "winright", "altright", "apps"})


class SafetyViolation(RuntimeError):
    """输入意图被安全护栏拦截。"""

    def __init__(self, reason: str, action: InputAction) -> None:
        super().__init__(f"输入被拦截：{reason}（action={action}）")
        self.reason = reason
        self.action = action


@dataclass(frozen=True, slots=True)
class InputAction:
    """一次待执行的输入意图。"""

    kind: str
    key: str | None = None
    x: int | None = None
    y: int | None = None
    button: str = "left"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """校验结果。"""

    allowed: bool
    reason: str
    action: InputAction


@dataclass(frozen=True, slots=True)
class RateLimitConfig:
    """速率限制：window_seconds 内最多 max_events 次输入。"""

    max_events: int = 20
    window_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.max_events < 1:
            raise ValueError("max_events 至少为 1")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds 必须为正")


class SafetyValidator:
    """输入安全校验器（kill switch / 速率限制 / 白名单）。"""

    def __init__(
        self,
        *,
        bounds: ScreenBounds | None = None,
        allowed_keys: frozenset[str] | None = None,
        forbidden_keys: frozenset[str] | None = None,
        rate_limit: RateLimitConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bounds = bounds
        self._allowed_keys = DEFAULT_SUPPORTED_KEYS if allowed_keys is None else allowed_keys
        self._forbidden_keys = FORBIDDEN_KEYS if forbidden_keys is None else forbidden_keys
        self._rate_limit = RateLimitConfig() if rate_limit is None else rate_limit
        self._clock = clock
        self._events: deque[float] = deque()
        self._kill_switch_engaged = False
        self._kill_switch_reason = ""
        self._backends: list[InputBackend] = []

    @property
    def kill_switch_engaged(self) -> bool:
        """kill switch 是否已触发。"""
        return self._kill_switch_engaged

    @property
    def kill_switch_reason(self) -> str:
        """触发 kill switch 的原因。"""
        return self._kill_switch_reason

    @property
    def allowed_keys(self) -> frozenset[str]:
        """允许的按键白名单。"""
        return self._allowed_keys

    def bind_backend(self, backend: InputBackend) -> None:
        """绑定受护栏管辖的输入后端（kill switch 触发时立即 stop）。"""
        if backend not in self._backends:
            self._backends.append(backend)

    def engage_kill_switch(self, reason: str = "") -> None:
        """触发 kill switch：立即停止所有已绑定后端，之后拒绝全部输入。"""
        self._kill_switch_engaged = True
        self._kill_switch_reason = reason or "manual"
        LOGGER.warning("kill switch 触发：%s", self._kill_switch_reason)
        for backend in self._backends:
            backend.stop()

    def release_kill_switch(self) -> None:
        """解除 kill switch（注意：已 stop 的后端不可复用，必须重新创建）。"""
        self._kill_switch_engaged = False
        self._kill_switch_reason = ""

    def check(self, action: InputAction) -> ValidationResult:
        """校验一次输入意图；不抛异常，返回放行/拦截及原因。"""
        if action.kind == ACTION_STOP:
            return ValidationResult(allowed=True, reason="停止动作始终放行", action=action)
        if self._kill_switch_engaged:
            return ValidationResult(
                allowed=False,
                reason=f"kill switch 已触发（{self._kill_switch_reason}）",
                action=action,
            )
        if action.kind not in SUPPORTED_ACTIONS:
            return ValidationResult(
                allowed=False, reason=f"未知动作 {action.kind!r}", action=action
            )

        if action.kind in (ACTION_PRESS, ACTION_RELEASE):
            reason = self._check_key(action.key)
            if reason:
                return ValidationResult(allowed=False, reason=reason, action=action)

        if action.kind in (ACTION_MOVE, ACTION_CLICK):
            reason = self._check_point(action.x, action.y)
            if reason:
                return ValidationResult(allowed=False, reason=reason, action=action)
            if action.kind == ACTION_CLICK and action.button not in CLICK_BUTTONS:
                return ValidationResult(
                    allowed=False,
                    reason=f"鼠标按键 {action.button!r} 不在白名单",
                    action=action,
                )

        reason = self._check_rate_limit()
        if reason:
            return ValidationResult(allowed=False, reason=reason, action=action)

        self._events.append(self._clock())
        return ValidationResult(allowed=True, reason="放行", action=action)

    def enforce(self, action: InputAction) -> ValidationResult:
        """校验并在拦截时抛 SafetyViolation（禁止静默丢弃输入）。"""
        result = self.check(action)
        if not result.allowed:
            raise SafetyViolation(result.reason, action)
        return result

    def _check_key(self, key: str | None) -> str | None:
        if not isinstance(key, str) or not key.strip():
            return "按键名非法"
        normalized = key.strip().lower()
        if normalized in self._forbidden_keys:
            return f"按键 {normalized!r} 属于禁止输入"
        if normalized not in self._allowed_keys:
            return f"按键 {normalized!r} 不在允许白名单内"
        return None

    def _check_point(self, x: int | None, y: int | None) -> str | None:
        if self._bounds is None:
            return None
        if x is None or y is None:
            return "坐标缺失"
        try:
            self._bounds.validate(x, y)
        except InputBackendError as exc:
            return f"坐标越界：{exc}"
        return None

    def _check_rate_limit(self) -> str | None:
        now = self._clock()
        window_start = now - self._rate_limit.window_seconds
        while self._events and self._events[0] < window_start:
            self._events.popleft()
        if len(self._events) >= self._rate_limit.max_events:
            return (
                f"超出速率限制：{self._rate_limit.window_seconds}s 内最多 "
                f"{self._rate_limit.max_events} 次输入"
            )
        return None
