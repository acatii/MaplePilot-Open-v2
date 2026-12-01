"""MaplePilot input 包：执行层：InputBackend 接口与具体后端实现（MVP 默认 software）。

阶段 2 公开接口：InputBackend / ScreenBounds / create_backend / SoftwareInputBackend。
硬约束与禁止事项见 README.md 与 项目简报.md。
"""

from .backend import (
    CLICK_BUTTONS,
    DEFAULT_SUPPORTED_KEYS,
    InputBackend,
    InputBackendError,
    InputBackendStoppedError,
    InputInjectionError,
    InputKeyNotSupportedError,
    InputOutOfBoundsError,
    ScreenBounds,
)
from .factory import (
    BACKEND_HARDWARE_ISOLATION,
    BACKEND_SOFTWARE,
    BACKEND_VM_ISOLATED,
    RESERVED_BACKENDS,
    BackendConfig,
    create_backend,
)
from .key_state import (
    DEFAULT_AXIS_GROUPS,
    DIRECTION_KEYS,
    KeyStateError,
    KeyStateManager,
    KeyStateSnapshot,
)
from .software import SoftwareInputBackend

__all__ = [
    "CLICK_BUTTONS",
    "DEFAULT_SUPPORTED_KEYS",
    "InputBackend",
    "InputBackendError",
    "InputBackendStoppedError",
    "InputInjectionError",
    "InputKeyNotSupportedError",
    "InputOutOfBoundsError",
    "ScreenBounds",
    "BACKEND_HARDWARE_ISOLATION",
    "BACKEND_SOFTWARE",
    "BACKEND_VM_ISOLATED",
    "RESERVED_BACKENDS",
    "BackendConfig",
    "create_backend",
    "SoftwareInputBackend",
    # P0-2：按键状态管理
    "DEFAULT_AXIS_GROUPS",
    "DIRECTION_KEYS",
    "KeyStateError",
    "KeyStateManager",
    "KeyStateSnapshot",
]
