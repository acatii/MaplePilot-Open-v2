"""MaplePilot core 包：运行时、配置、日志、状态机、kill switch。

阶段 P0-1 实现配置体系（`config.py`）：分层加载 + 严格校验 + 来源留痕 + 体检接口。
其余职责（日志、状态机、kill switch）仍待后续阶段实现。

设计原则见 `core/config.py` 的模块文档与 `ANALYSIS_CONFIG_AI3.md`。
硬约束与禁止事项见 README.md 与 项目简报.md。
"""

from __future__ import annotations

from core.config import (
    CONFIG_DIR_NAME,
    DEFAULT_CONFIG_NAME,
    ENV_PREFIX,
    HARD_FORBIDDEN_KEYS,
    HARD_MAX_ACTIONS_PER_SECOND,
    HARD_MAX_ITERATIONS,
    LOCAL_CONFIG_NAME,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    SOURCE_CLI,
    SOURCE_DEFAULT,
    SOURCE_ENV,
    SOURCE_FILE,
    SUPPORTED_SCHEMA_VERSION,
    AppConfig,
    CaptureConfig,
    ConfigError,
    ConfigNotFoundError,
    ConfigSchemaError,
    ConfigValueError,
    HumanizeConfig,
    InputConfig,
    LoggingConfig,
    LoopConfig,
    PerceptionConfig,
    SafetyConfig,
    SpatialConfig,
    TacticalConfig,
    WindowConfig,
    assert_known_keys,
    deep_merge_with_provenance,
    default_config_path,
    dump_config,
    load_config,
    validate_config,
)

__all__ = [
    # 常量
    "CONFIG_DIR_NAME",
    "DEFAULT_CONFIG_NAME",
    "ENV_PREFIX",
    "HARD_FORBIDDEN_KEYS",
    "HARD_MAX_ACTIONS_PER_SECOND",
    "HARD_MAX_ITERATIONS",
    "LOCAL_CONFIG_NAME",
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "SOURCE_CLI",
    "SOURCE_DEFAULT",
    "SOURCE_ENV",
    "SOURCE_FILE",
    "SUPPORTED_SCHEMA_VERSION",
    # 配置对象
    "AppConfig",
    "CaptureConfig",
    "HumanizeConfig",
    "InputConfig",
    "LoggingConfig",
    "LoopConfig",
    "PerceptionConfig",
    "SafetyConfig",
    "SpatialConfig",
    "TacticalConfig",
    "WindowConfig",
    # 异常
    "ConfigError",
    "ConfigNotFoundError",
    "ConfigSchemaError",
    "ConfigValueError",
    # 函数
    "assert_known_keys",
    "default_config_path",
    "deep_merge_with_provenance",
    "dump_config",
    "load_config",
    "validate_config",
]
