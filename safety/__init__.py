"""MaplePilot safety 包：运行时护栏：validator + confirmation + audit。

阶段 2 公开接口：SafetyValidator / InputAction / ValidationResult / RateLimitConfig。
阶段 5 才实现 audit；confirmation 尚未实现（不得被任何输入路径绕过）。
"""

from .validator import (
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
    ValidationResult,
)
from .watchdog import (
    DEFAULT_MAX_HOLD_SECONDS,
    DEFAULT_TIMEOUT_FACTOR,
    HARD_MAX_HOLD_SECONDS,
    KeyWatchdog,
    StuckKey,
    WatchdogConfig,
    WatchdogError,
    WatchdogReport,
)

__all__ = [
    "ACTION_CLICK",
    "ACTION_MOVE",
    "ACTION_PRESS",
    "ACTION_RELEASE",
    "ACTION_STOP",
    "FORBIDDEN_KEYS",
    "InputAction",
    "RateLimitConfig",
    "SafetyValidator",
    "SafetyViolation",
    "ValidationResult",
    # P0-2：按键死锁看门狗
    "DEFAULT_MAX_HOLD_SECONDS",
    "DEFAULT_TIMEOUT_FACTOR",
    "HARD_MAX_HOLD_SECONDS",
    "KeyWatchdog",
    "StuckKey",
    "WatchdogConfig",
    "WatchdogError",
    "WatchdogReport",
]
