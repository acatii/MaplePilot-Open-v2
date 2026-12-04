"""配置加载、分层合并、严格校验与来源留痕（P0-1）。

三条硬原则
==========

1. **失败要响**：未知键、类型不符、越界一律抛错，绝不静默忽略或猜默认值。
   拼错的键名若被静默忽略，用户会以为参数生效了，实际跑的是默认值——
   这与本项目 D1 修掉的「冒烟假阳性」是同一种病。

2. **只能收紧**：安全相关的上限写在代码常量里（`HARD_*`），配置只能让它更保守。
   配置写超限值**直接报错**，而不是静默钳制到上限——静默钳制会让用户
   以为自己的值生效了。

3. **可审计**：每个最终生效的值都记下它来自哪一层
   （`default` / `file` / `env` / `cli`），存进 `AppConfig.provenance`。
   出事时第一个问题是"这个值到底哪来的"。

格式无关性
==========
TOML 是当前选型（标准库 `tomllib`，零第三方依赖）。**唯一**依赖具体格式的函数是
`_read_mapping()`；换 YAML/JSON 只需改它和 `DEFAULT_CONFIG_NAME`，
其余合并/校验/构造逻辑一行不动。

TOML 没有 `null` 字面量 —— 「键缺失 = 未设置」
==============================================
本项目的约定是「**键缺失 = 未设置**」。因此：
- `capture.roi` 注释掉 -> `CaptureConfig.roi is None`（全窗口）；
- `spatial.calibration` 整段注释掉 -> `SpatialConfig.calibration is None`（未标定，必须拒绝）；
- `humanize.seed` 注释掉 -> `HumanizeConfig.seed is None`（真随机）。

**这条约定必须在换格式时重新确认**：YAML 有 `null`，`key: null` 与「键不存在」
是两种写法；若将来改用 YAML，必须显式决定「`null` 算不算未设置」，
否则同一份配置在两种格式下行为不一致（AI3 对比报告「附加条」）。

两层校验的分工
==============
| 层 | 函数 | 管什么 | 失败方式 |
| --- | --- | --- | --- |
| 加载期 | `load_config()` | 结构、类型、越界、未知键、schema 版本 | 抛 `ConfigError` 子类 |
| 体检期 | `validate_config()` | 业务完整性（未标定、键位缺失、文件不存在） | 返回问题列表 |

为什么要分两层：结构错误必须立刻中止（否则后面全是垃圾数据）；
业务未就绪则不该让 `--help` 都跑不了，应由调用方决定打印还是中止。
这是从 AI3 的 `maplestory-automation` 学来的「体检模型」，但把两个层级拆得更清楚。

分层优先级（后者覆盖前者）
==========================
```text
hardcoded_defaults  <  config/default.toml  <  config/local.toml  <  环境变量  <  CLI overrides
```
"""

from __future__ import annotations

import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

# ---------------------------------------------------------------- 版本与路径常量

#: 当前支持的配置结构版本。`meta.schema_version` 不匹配直接报错，
#: 避免用新代码读旧配置导致语义漂移（例如字段含义悄悄变化）。
SUPPORTED_SCHEMA_VERSION: Final[int] = 1

#: 默认配置文件名（相对 `config/` 目录）。
DEFAULT_CONFIG_NAME: Final[str] = "default.toml"

#: 本地覆盖文件名（可选，不入库）。
#:
#: **必须与默认配置放在同一目录**（见 AI3 对比报告「设计一」）。
#: 反例（maplebot-sychen 踩过的坑）：若按 CWD 或按 `root/config` 拼路径，
#: 从别的目录启动时会**静默**读不到个人覆盖，用户以为生效了、实际跑的是出厂值。
#: 因此 `load_config()` 把它锚定到 `default_path.parent`，而不是 `root`。
LOCAL_CONFIG_NAME: Final[str] = "local.toml"

#: 配置目录名（相对项目根）。
CONFIG_DIR_NAME: Final[str] = "config"

# ---------------------------------------------------------------- 安全硬上限（只进代码）

#: 每秒最大动作数的**代码硬上限**。配置只能 <= 此值，永远不能放大。
HARD_MAX_ACTIONS_PER_SECOND: Final[int] = 12

#: 循环迭代硬上限（与既有关卡一致：只允许调小）。
HARD_MAX_ITERATIONS: Final[int] = 5

#: 禁用键基线。配置只能通过 `extra_forbidden_keys` 追加，不能删减。
HARD_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {"win", "winleft", "winright", "altright", "apps"}
)

#: 合法安全模式。
VALID_SAFETY_MODES: Final[frozenset[str]] = frozenset({"CONTROLLED_EXECUTION", "DRY_RUN"})

#: 合法日志级别。
VALID_LOG_LEVELS: Final[frozenset[str]] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)

# ---------------------------------------------------------------- 来源层标记

SOURCE_DEFAULT: Final[str] = "default"
SOURCE_FILE: Final[str] = "file"
SOURCE_ENV: Final[str] = "env"
SOURCE_CLI: Final[str] = "cli"

#: 环境变量前缀。命名约定：`MAPLEPILOT__INPUT__HOLD_SECONDS__MAX=0.15`
#: 双下划线分隔层级，与点分键一一对应；只允许覆盖**已存在**的键。
ENV_PREFIX: Final[str] = "MAPLEPILOT__"


# ---------------------------------------------------------------- 异常


class ConfigError(Exception):
    """配置相关错误的基类。

    所有子类的 `str()` 都必须带上**完整键路径**（如 `input.keymap.jump`），
    否则用户无法定位到底哪一行写错了。
    """


class ConfigNotFoundError(ConfigError):
    """配置文件缺失。默认配置文件必须存在；`local` 覆盖文件可选。"""


class ConfigSchemaError(ConfigError):
    """结构错误：未知键、缺少必填键、`schema_version` 不匹配、类型不符。"""


class ConfigValueError(ConfigError):
    """取值错误：越界、枚举值非法、区间反转。"""


# ---------------------------------------------------------------- 分块配置（全部 frozen）


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    """校验 value 是映射，否则抛 ConfigSchemaError（带键路径）。"""
    if not isinstance(value, Mapping):
        raise ConfigSchemaError(f"配置项 {path!r} 必须是表（table），实际是 {type(value).__name__}")
    return value


def _require_bool(value: Any, path: str) -> bool:
    """严格布尔：不接受 0/1 冒充（TOML 里 `true`/`false` 与整数是不同类型）。"""
    if not isinstance(value, bool):
        raise ConfigSchemaError(f"配置项 {path!r} 必须是布尔值，实际是 {type(value).__name__}")
    return value


def _require_int(value: Any, path: str) -> int:
    """严格整数：bool 是 int 的子类，必须显式排除。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigSchemaError(f"配置项 {path!r} 必须是整数，实际是 {type(value).__name__}")
    return value


def _require_float(value: Any, path: str) -> float:
    """接受 int 与 float（TOML 里 `0.6` 是 float，`1` 是 int），但不接受 bool。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigSchemaError(f"配置项 {path!r} 必须是数字，实际是 {type(value).__name__}")
    return float(value)


def _require_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ConfigSchemaError(f"配置项 {path!r} 必须是字符串，实际是 {type(value).__name__}")
    return value


def _require_literal(value: Any, path: str, allowed: frozenset[str] | tuple[str, ...]) -> str:
    text = _require_str(value, path)
    if text not in allowed:
        raise ConfigValueError(
            f"配置项 {path!r} 的取值 {text!r} 非法，允许的值：{sorted(allowed)}"
        )
    return text


@dataclass(frozen=True, slots=True)
class WindowConfig:
    """窗口发现与绑定（ADR-6）。"""

    title_keyword: str = "YOUR_CLIENT_TITLE"
    prefer_largest: bool = True
    dpi_aware: bool = True

    def __post_init__(self) -> None:
        if not self.title_keyword.strip():
            raise ConfigValueError("配置项 'window.title_keyword' 不能为空")
        # 通配符会让"包含匹配"退化成任意匹配，等于放弃窗口识别
        for bad in ("*", "?"):
            if bad in self.title_keyword:
                raise ConfigValueError(
                    f"配置项 'window.title_keyword' 不得含通配符 {bad!r}："
                    "窗口识别必须是一个具体的稳定标识"
                )


def _check_ms_range(
    value: float, allowed: tuple[float, float], where: str
) -> None:
    """校验毫秒级时序参数落在允许区间内。

    为什么越界要报错而不是钳制：这两个值直接决定"动作看起来连不连贯"。
    静默钳制会让用户以为自己写的值生效了，实际跑的是别的数——
    这与本项目「不静默钳制安全参数」的一贯原则一致。
    """
    low, high = allowed
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigValueError(f"配置项 {where!r} 必须是数字，实际：{value!r}")
    if value < low or value > high:
        raise ConfigValueError(
            f"配置项 {where!r} 必须在 [{low:g}, {high:g}] 毫秒之间，实际 {value:g}。"
            "该区间来自实战经验，超出范围会让动作失去连贯性或被游戏合并。"
        )


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    """截图参数。"""

    provider: Literal["windows", "mock"] = "windows"
    target_fps: int = 20
    roi: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.target_fps < 1 or self.target_fps > 240:
            raise ConfigValueError(
                f"配置项 'capture.target_fps' 必须落在 [1, 240]，实际 {self.target_fps}"
            )
        if self.roi is not None:
            left, top, width, height = self.roi
            if width <= 0 or height <= 0:
                raise ConfigValueError(
                    f"配置项 'capture.roi' 的宽高必须为正，实际 {width}x{height}"
                )
            if left < 0 or top < 0:
                raise ConfigValueError(
                    f"配置项 'capture.roi' 的 left/top 不得为负，实际 ({left}, {top})"
                )


#: 复合键重叠与反向键间隙的允许区间（毫秒）。
#: 这两个区间来自总监的实战经验总结，越界即报错而不是静默钳制。
#: 下限 20ms：低于这个值时游戏可能把两次输入合并成一帧。
#: 上限 80/70ms：高于这个值时动作已经失去连贯性（人能感知到卡顿）。
HARD_OVERLAP_MS_RANGE: Final[tuple[float, float]] = (20.0, 80.0)
HARD_OPPOSITE_GAP_MS_RANGE: Final[tuple[float, float]] = (20.0, 70.0)

#: 默认时序（毫秒）。取两个区间的中位，与 maplebot-limkoaniun 的
#: TAP_S=50ms 同一量级。**这是占位值**，总监可在 config/default.toml 里直接改。
DEFAULT_OVERLAP_MS: Final[float] = 40.0
DEFAULT_OPPOSITE_GAP_MS: Final[float] = 40.0


@dataclass(frozen=True, slots=True)
class InputConfig:
    """执行层输入参数。"""

    backend: Literal["software", "hardware", "vm"] = "software"
    release_opposite_first: bool = True
    hold_min: float = 0.04
    hold_max: float = 0.20
    keymap: Mapping[str, str] = field(default_factory=dict)
    #: 复合键重叠（毫秒）：按新键时旧键至少再按住这么久，避免出现"先停再按"的空档。
    overlap_ms: float = DEFAULT_OVERLAP_MS
    #: 反向键间隙（毫秒）：松开反向键后等待这么久再按新方向，避免被判为同时按下。
    opposite_gap_ms: float = DEFAULT_OPPOSITE_GAP_MS

    def __post_init__(self) -> None:
        if self.hold_min <= 0:
            raise ConfigValueError(
                f"配置项 'input.hold_seconds.min' 必须为正，实际 {self.hold_min}"
            )
        if self.hold_min >= self.hold_max:
            raise ConfigValueError(
                "配置项 'input.hold_seconds.min' 必须严格小于 'input.hold_seconds.max'，"
                f"实际 min={self.hold_min} max={self.hold_max}"
            )
        _check_ms_range(
            self.overlap_ms, HARD_OVERLAP_MS_RANGE, "input.timing.overlap_ms"
        )
        _check_ms_range(
            self.opposite_gap_ms,
            HARD_OPPOSITE_GAP_MS_RANGE,
            "input.timing.opposite_gap_ms",
        )
        for semantic, key in self.keymap.items():
            if not semantic.strip():
                raise ConfigValueError("配置项 'input.keymap' 出现空的语义键名")
            if not key.strip():
                raise ConfigValueError(f"配置项 'input.keymap.{semantic}' 的按键不能为空")


@dataclass(frozen=True, slots=True)
class HumanizeConfig:
    """拟人化开关与行为档案。"""

    enabled: bool = True
    seed: int | None = None
    profile: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seed is not None and self.seed < 0:
            raise ConfigValueError(f"配置项 'humanize.seed' 不得为负，实际 {self.seed}")


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    """感知阈值与模型路径。"""

    min_confidence: float = 0.60
    iou_threshold: float = 0.45
    onnx_model: Path | None = None
    templates_dir: Path | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ConfigValueError(
                f"配置项 'perception.min_confidence' 必须落在 [0, 1]，实际 {self.min_confidence}"
            )
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ConfigValueError(
                f"配置项 'perception.iou_threshold' 必须落在 [0, 1]，实际 {self.iou_threshold}"
            )


@dataclass(frozen=True, slots=True)
class SpatialConfig:
    """小地图 -> world 坐标标定参数。"""

    minimap_side_px: int = 200
    fit_mode: Literal["contain", "stretch"] = "contain"
    calibration: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.minimap_side_px <= 0:
            raise ConfigValueError(
                f"配置项 'spatial.minimap_side_px' 必须为正，实际 {self.minimap_side_px}"
            )
        if self.calibration is not None:
            required = ("origin_x", "origin_y", "scale_x", "scale_y")
            missing = [name for name in required if name not in self.calibration]
            if missing:
                raise ConfigSchemaError(
                    f"配置项 'spatial.calibration' 缺少字段 {missing}；"
                    "标定要么四项齐全，要么整段注释掉表示未标定"
                )
            if self.calibration["scale_x"] == 0 or self.calibration["scale_y"] == 0:
                raise ConfigValueError(
                    "配置项 'spatial.calibration.scale_x/scale_y' 不得为 0（会导致坐标塌缩）"
                )


@dataclass(frozen=True, slots=True)
class TacticalConfig:
    """战术层距离，一律 world 单位（ADR-2）。"""

    attack_range: float = 120.0
    safe_distance: float = 60.0
    approach_deadzone: float = 15.0

    def __post_init__(self) -> None:
        if self.attack_range <= 0:
            raise ConfigValueError(
                f"配置项 'tactical.attack_range' 必须为正，实际 {self.attack_range}"
            )
        if self.safe_distance < 0:
            raise ConfigValueError(
                f"配置项 'tactical.safe_distance' 不得为负，实际 {self.safe_distance}"
            )
        if self.approach_deadzone < 0:
            raise ConfigValueError(
                f"配置项 'tactical.approach_deadzone' 不得为负，实际 {self.approach_deadzone}"
            )


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    """运行时护栏参数。**所有上限只能收紧，不能放宽。**"""

    mode: str = "CONTROLLED_EXECUTION"
    max_actions_per_second: int = 8
    require_confirmation: bool = False
    kill_switch_hotkey: str = "f12"
    extra_forbidden_keys: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.mode not in VALID_SAFETY_MODES:
            raise ConfigValueError(
                f"配置项 'safety.mode' 的取值 {self.mode!r} 非法，"
                f"允许的值：{sorted(VALID_SAFETY_MODES)}"
            )
        if self.max_actions_per_second < 1:
            raise ConfigValueError(
                "配置项 'safety.max_actions_per_second' 必须 >= 1，"
                f"实际 {self.max_actions_per_second}"
            )
        # 关键防呆：越界**报错**而不是静默钳制到上限。
        # 静默钳制会让用户以为自己写的值生效了。
        if self.max_actions_per_second > HARD_MAX_ACTIONS_PER_SECOND:
            raise ConfigValueError(
                f"配置项 'safety.max_actions_per_second' = {self.max_actions_per_second} "
                f"超过代码硬上限 {HARD_MAX_ACTIONS_PER_SECOND}；安全参数只能收紧，不能放宽"
            )
        if not self.kill_switch_hotkey.strip():
            raise ConfigValueError("配置项 'safety.kill_switch_hotkey' 不能为空")

    @property
    def forbidden_keys(self) -> frozenset[str]:
        """基线 ∪ 追加。配置只能加，不能减——所以这里用并集而非替换。"""
        return HARD_FORBIDDEN_KEYS | self.extra_forbidden_keys


@dataclass(frozen=True, slots=True)
class LoopConfig:
    """无人值守循环参数。"""

    max_iterations: int = 5
    hp_potion_percent: int = 50
    mp_potion_percent: int = 50
    buffs: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ConfigValueError(
                f"配置项 'loop.max_iterations' 必须 >= 1，实际 {self.max_iterations}"
            )
        if self.max_iterations > HARD_MAX_ITERATIONS:
            raise ConfigValueError(
                f"配置项 'loop.max_iterations' = {self.max_iterations} "
                f"超过代码硬上限 {HARD_MAX_ITERATIONS}；安全参数只能收紧，不能放宽"
            )
        for name, value in (
            ("hp_potion_percent", self.hp_potion_percent),
            ("mp_potion_percent", self.mp_potion_percent),
        ):
            if not 10 <= value <= 90:
                raise ConfigValueError(
                    f"配置项 'loop.{name}' 必须落在 [10, 90]，实际 {value}"
                )
        for index, buff in enumerate(self.buffs):
            key = buff.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ConfigSchemaError(
                    f"配置项 'loop.buffs[{index}].key' 必须是非空字符串，实际 {key!r}"
                )
            interval = buff.get("interval_seconds")
            if isinstance(interval, bool) or not isinstance(interval, (int, float)):
                raise ConfigSchemaError(
                    f"配置项 'loop.buffs[{index}].interval_seconds' 必须是数字，实际 {interval!r}"
                )
            if interval <= 0:
                raise ConfigValueError(
                    f"配置项 'loop.buffs[{index}].interval_seconds' 必须为正，实际 {interval}"
                )


@dataclass(frozen=True, slots=True)
class MotionConfig:
    """运动物理模型参数（方案 B：持续按住 + 预测刹车）。

    出处：AI3 `src/vision/world_filter.py:76-90`、`no_minimap_lab/visual_motion.py:54`。
    调研报告：`docs/RESEARCH_HUMANIZED_MOTION_MODEL.md`

    这些参数决定"什么时候松手"：松早了走不到位，松晚了冲过头。
    默认值来自 AI3 实测标定。
    """

    # 【2026-12-01 废弃】push_accel / drag_accel / max_speed 不再参与主循环刹车，
    # 速度一律来自被动实测（loop.motion_engine）。字段保留仅为兼容旧配置文件。
    push_accel: float = 1500.0
    drag_accel: float = 900.0
    max_speed: float = 125.0
    #: 移速百分比。默认 100（人工基准），不跟随任何个人的装备加成。
    speed_percent: float = 100.0
    input_delay: float = 0.025
    control_period: float = 0.016
    #: 速度 EMA 系数（新样本权重）：统一 0.8 旧 + 0.2 新。
    velocity_alpha: float = 0.2
    #: 单次"持续按住"调用上限（秒）。
    max_sustain_seconds: float = 2.0
    #: 卡死判定时间阈值（秒）。对标 AI3 settings.py:127 的 stuck_s = 2.5。
    stuck_timeout_s: float = 2.5
    #: 卡死判定位移阈值（小地图像素）。对标 AI3 machine.py:65 的 STUCK_EPS。
    stuck_eps_px: float = 0.004
    #: 脱困第一级反向走动时长（秒）。
    escape_reverse_s: float = 0.4
    #: 精调容差（小地图像素）与点按时长（秒）。
    fine_tolerance_px: float = 3.0
    fine_press_s: float = 0.030
    fine_release_s: float = 0.045

    def __post_init__(self) -> None:
        for name in (
            "push_accel",
            "drag_accel",
            "max_speed",
            "speed_percent",
            "control_period",
            "max_sustain_seconds",
            "stuck_timeout_s",
            "fine_tolerance_px",
            "fine_press_s",
            "fine_release_s",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigSchemaError(
                    f"配置项 'motion.{name}' 必须是数字，实际 {value!r}"
                )
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ConfigValueError(
                    f"配置项 'motion.{name}' 必须为正的有限值，实际 {value}"
                )
        for name in ("input_delay", "velocity_alpha", "escape_reverse_s", "stuck_eps_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigSchemaError(
                    f"配置项 'motion.{name}' 必须是数字，实际 {value!r}"
                )
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ConfigValueError(
                    f"配置项 'motion.{name}' 不能为负，实际 {value}"
                )
        if not 0.0 < float(self.velocity_alpha) <= 1.0:
            raise ConfigValueError(
                f"配置项 'motion.velocity_alpha' 必须落在 (0, 1]，"
                f"实际 {self.velocity_alpha}"
            )

    @property
    def v_max(self) -> float:
        """当前移速下的满速（world px/s）。"""
        return float(self.max_speed) * float(self.speed_percent) / 100.0


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """日志与审计。"""

    level: str = "INFO"
    audit_path: Path | None = None

    def __post_init__(self) -> None:
        if self.level not in VALID_LOG_LEVELS:
            raise ConfigValueError(
                f"配置项 'logging.level' 的取值 {self.level!r} 非法，"
                f"允许的值：{sorted(VALID_LOG_LEVELS)}"
            )


@dataclass(frozen=True, slots=True)
class AppConfig:
    """配置聚合根。

    业务代码**只接受这一个对象**，不接受裸 dict——这样拼错的键在加载阶段
    就会被拦住，而不是在运行时静默取到默认值。
    """

    meta: Mapping[str, Any]
    window: WindowConfig
    capture: CaptureConfig
    input: InputConfig
    humanize: HumanizeConfig
    perception: PerceptionConfig
    spatial: SpatialConfig
    tactical: TacticalConfig
    safety: SafetyConfig
    loop: LoopConfig
    logging: LoggingConfig
    motion: MotionConfig = field(default_factory=MotionConfig)
    #: 键路径 -> 来源层标记（`default` / `file:xxx` / `env` / `cli`）。
    provenance: Mapping[str, str] = field(default_factory=dict)
    #: 项目根目录，用于把配置里的相对路径解析成绝对路径。
    root: Path = field(default_factory=Path.cwd)

    def source_of(self, dotted_key: str) -> str | None:
        """查询某个配置键最终来自哪一层；未知键返回 None。"""
        return self.provenance.get(dotted_key)

    def resolve_path(self, relative: Path | str | None) -> Path | None:
        """把配置里的相对路径解析成绝对路径（相对项目根）。"""
        if relative is None:
            return None
        path = Path(relative)
        return path if path.is_absolute() else (self.root / path)


# ---------------------------------------------------------------- 合并与来源留痕


def deep_merge_with_provenance(
    layers: list[tuple[str, Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """深合并多层配置，并记录每个**叶子键**的来源层。冲突时后者胜。

    `layers` 顺序即优先级（低 -> 高）。返回 `(合并结果, {点分键: 来源})`。
    """
    merged: dict[str, Any] = {}
    provenance: dict[str, str] = {}
    for source, layer in layers:
        _merge_into(merged, provenance, layer, source, prefix="")
    return merged, provenance


def _merge_into(
    target: dict[str, Any],
    provenance: dict[str, str],
    layer: Mapping[str, Any],
    source: str,
    *,
    prefix: str,
) -> None:
    """递归合并一层配置到 target，并把叶子键的来源写进 provenance。"""
    for key, value in layer.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and not _is_leaf_table(value):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = {}
                target[key] = existing
            _merge_into(existing, provenance, value, source, prefix=f"{dotted}.")
        else:
            target[key] = value
            provenance[dotted] = source


def _is_leaf_table(value: Mapping[str, Any]) -> bool:
    """空表视为叶子（否则无法区分"显式置空"与"没有子键"）。

    本项目里空表只出现在 `extra_forbidden_keys = []` 这类数组上，不会走到这里，
    因此保守地按"非叶子"处理，保证嵌套表能被逐键记录来源。
    """
    return False


def _flatten_keys(mapping: Mapping[str, Any], *, prefix: str = "") -> set[str]:
    """把嵌套配置摊平成点分键集合（数组不展开，整体算一个叶子）。"""
    keys: set[str] = set()
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            keys |= _flatten_keys(value, prefix=f"{dotted}.")
        else:
            keys.add(dotted)
    return keys


def assert_known_keys(
    merged: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
) -> None:
    """未知键必须报错，而不是警告或忽略。

    拼错的键名（`hold_second` vs `hold_seconds`）若被静默忽略，
    用户会以为参数生效了，实际跑的是默认值——这正是"假阳性"的同一种病。
    """
    allowed = _flatten_keys(_SCHEMA_KEYS) if schema is None else _flatten_keys(schema)
    actual = _flatten_keys(merged)
    unknown = sorted(actual - allowed)
    if unknown:
        hints = []
        for key in unknown:
            suggestion = _closest_key(key, allowed)
            hints.append(f"{key!r}" + (f"（是否想写 {suggestion!r}？）" if suggestion else ""))
        raise ConfigSchemaError(
            "出现未知配置键：" + "、".join(hints) + "。未知键不会被忽略，请修正拼写或删除。"
        )


def _closest_key(target: str, candidates: set[str]) -> str | None:
    """给未知键找一个最接近的合法键名，仅用于错误提示。"""
    import difflib

    matches = difflib.get_close_matches(target, sorted(candidates), n=1, cutoff=0.7)
    return matches[0] if matches else None


#: 配置结构的"键骨架"。只描述**存在哪些键**，不描述取值，
#: 因此与 `config/default.toml` 的字段一一对应，且不重复维护默认值。
_SCHEMA_KEYS: Final[dict[str, Any]] = {
    "meta": {"schema_version": None, "profile": None},
    "window": {"title_keyword": None, "prefer_largest": None, "dpi_aware": None},
    "capture": {
        "provider": None,
        "target_fps": None,
        # roi 是子表而不是标量：TOML 里写 [capture.roi] 块，
        # 因此这里必须展开成四个子键，否则会被未知键校验误判。
        "roi": {"left": None, "top": None, "width": None, "height": None},
    },
    "input": {
        "backend": None,
        "release_opposite_first": None,
        "timing": {"overlap_ms": None, "opposite_gap_ms": None},
        "hold_seconds": {"min": None, "max": None},
        "keymap": {
            "left": None,
            "right": None,
            "up": None,
            "down": None,
            "jump": None,
            "attack": None,
            "attack2": None,
            "pickup": None,
            "potion_hp": None,
            "potion_mp": None,
        },
    },
    "motion": {
        "push_accel": None,
        "drag_accel": None,
        "max_speed": None,
        "speed_percent": None,
        "input_delay": None,
        "control_period": None,
        "velocity_alpha": None,
        "max_sustain_seconds": None,
        "stuck_timeout_s": None,
        "stuck_eps_px": None,
        "escape_reverse_s": None,
        "fine_tolerance_px": None,
        "fine_press_s": None,
        "fine_release_s": None,
    },
    "humanize": {
        "enabled": None,
        "seed": None,
        "profile": {
            "path_points": None,
            "curvature": None,
            "key_hold_base": None,
            "key_hold_sigma": None,
            "key_interval_base": None,
            "key_interval_sigma": None,
            "reaction_median": None,
            "reaction_sigma": None,
            "micro_pause_probability": None,
            "micro_pause_min": None,
            "micro_pause_max": None,
        },
    },
    "perception": {
        "min_confidence": None,
        "iou_threshold": None,
        "onnx_model": None,
        "templates_dir": None,
    },
    "spatial": {
        "minimap_side_px": None,
        "fit_mode": None,
        "calibration": {
            "origin_x": None,
            "origin_y": None,
            "scale_x": None,
            "scale_y": None,
        },
    },
    "tactical": {"attack_range": None, "safe_distance": None, "approach_deadzone": None},
    "safety": {
        "mode": None,
        "max_actions_per_second": None,
        "require_confirmation": None,
        "kill_switch_hotkey": None,
        "extra_forbidden_keys": None,
    },
    "loop": {
        "max_iterations": None,
        "hp_potion_percent": None,
        "mp_potion_percent": None,
        "buffs": None,
    },
    "logging": {"level": None, "audit_path": None},
}


# ---------------------------------------------------------------- 读取


def _read_mapping(path: Path) -> dict[str, Any]:
    """读一个配置文件成嵌套 dict。**这是唯一依赖具体格式的函数。**

    当前实现：TOML（标准库 `tomllib`，零第三方依赖）。
    换 YAML/JSON 只需替换本函数体 + `DEFAULT_CONFIG_NAME`。
    """
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigNotFoundError(f"无法读取配置文件 {path}：{exc}") from exc
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ConfigSchemaError(f"配置文件 {path} 不是合法 UTF-8：{exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigSchemaError(f"配置文件 {path} 不是合法 TOML：{exc}") from exc


# ---------------------------------------------------------------- 环境变量层


def _env_layer(env: Mapping[str, str]) -> dict[str, Any]:
    """把 `MAPLEPILOT__A__B=value` 形式的环境变量转成嵌套 dict。

    值的类型无法从字符串推断，因此这里只做**字符串原样保留**，
    由后续的 `_coerce` 按 schema 声明类型转换。这样做的好处是
    `MAPLEPILOT__SAFETY__MAX_ACTIONS_PER_SECOND=8` 能正确变成整数 8。
    """
    layer: dict[str, Any] = {}
    for name, raw in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        parts = [part.lower() for part in name[len(ENV_PREFIX) :].split("__") if part]
        if not parts:
            raise ConfigSchemaError(f"环境变量 {name} 缺少键路径")
        cursor = layer
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = raw
    return layer


def _coerce_env_values(
    merged: dict[str, Any],
    env: Mapping[str, str],
    provenance: dict[str, str],
) -> None:
    """把来自环境变量的字符串按 `_SCHEMA_KEYS` 推断出的类型就地转换。

    环境变量天生只有字符串，若不转换，`max_actions_per_second` 会变成 `"8"`，
    然后被 `_require_int` 拒绝——那不是用户的错，是加载器的责任。
    """
    for dotted, source in list(provenance.items()):
        if source != SOURCE_ENV:
            continue
        parts = dotted.split(".")
        cursor: Any = merged
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                cursor = None
                break
            cursor = cursor[part]
        if not isinstance(cursor, dict):
            continue
        key = parts[-1]
        if key not in cursor:
            continue
        cursor[key] = _infer_env_value(str(cursor[key]))


def _infer_env_value(raw: str) -> Any:
    """把环境变量字符串推断成 bool / int / float / str。"""
    lowered = raw.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


# ---------------------------------------------------------------- 构造各分块


def _build_window(raw: Mapping[str, Any]) -> WindowConfig:
    table = _require_mapping(raw.get("window", {}), "window")
    return WindowConfig(
        title_keyword=_require_str(
            table.get("title_keyword", "YOUR_CLIENT_TITLE"), "window.title_keyword"
        ),
        prefer_largest=_require_bool(table.get("prefer_largest", True), "window.prefer_largest"),
        dpi_aware=_require_bool(table.get("dpi_aware", True), "window.dpi_aware"),
    )


def _build_capture(raw: Mapping[str, Any]) -> CaptureConfig:
    table = _require_mapping(raw.get("capture", {}), "capture")
    roi_raw = table.get("roi")
    roi: tuple[int, int, int, int] | None = None
    if roi_raw is not None:
        roi_table = _require_mapping(roi_raw, "capture.roi")
        roi = (
            _require_int(roi_table.get("left"), "capture.roi.left"),
            _require_int(roi_table.get("top"), "capture.roi.top"),
            _require_int(roi_table.get("width"), "capture.roi.width"),
            _require_int(roi_table.get("height"), "capture.roi.height"),
        )
    return CaptureConfig(
        provider=_require_literal(
            table.get("provider", "windows"), "capture.provider", ("windows", "mock")
        ),
        target_fps=_require_int(table.get("target_fps", 20), "capture.target_fps"),
        roi=roi,
    )


def _build_input(raw: Mapping[str, Any]) -> InputConfig:
    table = _require_mapping(raw.get("input", {}), "input")
    hold = _require_mapping(table.get("hold_seconds", {}), "input.hold_seconds")
    timing = _require_mapping(table.get("timing", {}), "input.timing")
    keymap_raw = _require_mapping(table.get("keymap", {}), "input.keymap")
    keymap = {
        str(name): _require_str(value, f"input.keymap.{name}")
        for name, value in keymap_raw.items()
    }
    return InputConfig(
        backend=_require_literal(
            table.get("backend", "software"), "input.backend", ("software", "hardware", "vm")
        ),
        release_opposite_first=_require_bool(
            table.get("release_opposite_first", True), "input.release_opposite_first"
        ),
        hold_min=_require_float(hold.get("min", 0.04), "input.hold_seconds.min"),
        hold_max=_require_float(hold.get("max", 0.20), "input.hold_seconds.max"),
        keymap=keymap,
        overlap_ms=_require_float(
            timing.get("overlap_ms", DEFAULT_OVERLAP_MS), "input.timing.overlap_ms"
        ),
        opposite_gap_ms=_require_float(
            timing.get("opposite_gap_ms", DEFAULT_OPPOSITE_GAP_MS),
            "input.timing.opposite_gap_ms",
        ),
    )


def _build_humanize(raw: Mapping[str, Any]) -> HumanizeConfig:
    table = _require_mapping(raw.get("humanize", {}), "humanize")
    seed_raw = table.get("seed")
    profile_raw = _require_mapping(table.get("profile", {}), "humanize.profile")
    profile = {
        str(name): _require_float(value, f"humanize.profile.{name}")
        for name, value in profile_raw.items()
    }
    return HumanizeConfig(
        enabled=_require_bool(table.get("enabled", True), "humanize.enabled"),
        seed=None if seed_raw is None else _require_int(seed_raw, "humanize.seed"),
        profile=profile,
    )


def _build_perception(raw: Mapping[str, Any], root: Path) -> PerceptionConfig:
    table = _require_mapping(raw.get("perception", {}), "perception")

    def _path_or_none(value: Any, path: str) -> Path | None:
        if value is None:
            return None
        text = _require_str(value, path)
        candidate = Path(text)
        return candidate if candidate.is_absolute() else (root / candidate)

    return PerceptionConfig(
        min_confidence=_require_float(
            table.get("min_confidence", 0.60), "perception.min_confidence"
        ),
        iou_threshold=_require_float(table.get("iou_threshold", 0.45), "perception.iou_threshold"),
        onnx_model=_path_or_none(table.get("onnx_model"), "perception.onnx_model"),
        templates_dir=_path_or_none(table.get("templates_dir"), "perception.templates_dir"),
    )


def _build_spatial(raw: Mapping[str, Any]) -> SpatialConfig:
    table = _require_mapping(raw.get("spatial", {}), "spatial")
    calibration_raw = table.get("calibration")
    calibration: dict[str, float] | None = None
    if calibration_raw is not None:
        cal_table = _require_mapping(calibration_raw, "spatial.calibration")
        calibration = {
            str(name): _require_float(value, f"spatial.calibration.{name}")
            for name, value in cal_table.items()
        }
    return SpatialConfig(
        minimap_side_px=_require_int(table.get("minimap_side_px", 200), "spatial.minimap_side_px"),
        fit_mode=_require_literal(
            table.get("fit_mode", "contain"), "spatial.fit_mode", ("contain", "stretch")
        ),
        calibration=calibration,
    )


def _build_tactical(raw: Mapping[str, Any]) -> TacticalConfig:
    table = _require_mapping(raw.get("tactical", {}), "tactical")
    return TacticalConfig(
        attack_range=_require_float(table.get("attack_range", 120.0), "tactical.attack_range"),
        safe_distance=_require_float(table.get("safe_distance", 60.0), "tactical.safe_distance"),
        approach_deadzone=_require_float(
            table.get("approach_deadzone", 15.0), "tactical.approach_deadzone"
        ),
    )


def _build_safety(raw: Mapping[str, Any]) -> SafetyConfig:
    table = _require_mapping(raw.get("safety", {}), "safety")
    extra_raw = table.get("extra_forbidden_keys", [])
    if not isinstance(extra_raw, (list, tuple)):
        raise ConfigSchemaError(
            "配置项 'safety.extra_forbidden_keys' 必须是数组，"
            f"实际是 {type(extra_raw).__name__}"
        )
    extra = frozenset(_require_str(item, "safety.extra_forbidden_keys[]") for item in extra_raw)
    return SafetyConfig(
        mode=_require_str(table.get("mode", "CONTROLLED_EXECUTION"), "safety.mode"),
        max_actions_per_second=_require_int(
            table.get("max_actions_per_second", 8), "safety.max_actions_per_second"
        ),
        require_confirmation=_require_bool(
            table.get("require_confirmation", False), "safety.require_confirmation"
        ),
        kill_switch_hotkey=_require_str(
            table.get("kill_switch_hotkey", "f12"), "safety.kill_switch_hotkey"
        ),
        extra_forbidden_keys=extra,
    )


def _build_loop(raw: Mapping[str, Any]) -> LoopConfig:
    table = _require_mapping(raw.get("loop", {}), "loop")
    buffs_raw = table.get("buffs", [])
    if not isinstance(buffs_raw, (list, tuple)):
        raise ConfigSchemaError(
            f"配置项 'loop.buffs' 必须是数组，实际是 {type(buffs_raw).__name__}"
        )
    return LoopConfig(
        max_iterations=_require_int(table.get("max_iterations", 5), "loop.max_iterations"),
        hp_potion_percent=_require_int(
            table.get("hp_potion_percent", 50), "loop.hp_potion_percent"
        ),
        mp_potion_percent=_require_int(
            table.get("mp_potion_percent", 50), "loop.mp_potion_percent"
        ),
        buffs=tuple(dict(buff) for buff in buffs_raw),
    )


def _build_logging(raw: Mapping[str, Any], root: Path) -> LoggingConfig:
    table = _require_mapping(raw.get("logging", {}), "logging")
    audit_raw = table.get("audit_path")
    audit_path: Path | None = None
    if audit_raw is not None:
        text = _require_str(audit_raw, "logging.audit_path")
        candidate = Path(text)
        audit_path = candidate if candidate.is_absolute() else (root / candidate)
    return LoggingConfig(
        level=_require_str(table.get("level", "INFO"), "logging.level"),
        audit_path=audit_path,
    )


# ---------------------------------------------------------------- 主入口


def default_config_path(root: Path | None = None) -> Path:
    """默认配置文件路径：`<root>/config/default.toml`。"""
    base = Path.cwd() if root is None else Path(root)
    return base / CONFIG_DIR_NAME / DEFAULT_CONFIG_NAME


def load_config(
    *,
    root: Path | None = None,
    default_path: Path | None = None,
    local_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AppConfig:
    """按「默认 -> default 文件 -> local 文件 -> 环境变量 -> CLI」合并并校验。

    参数
    ----
    root:
        项目根目录，用于解析相对路径。缺省 `Path.cwd()`。
    default_path:
        默认配置文件。缺省 `<root>/config/default.toml`，**必须存在**。
    local_path:
        本地覆盖文件。缺省 `<default_path 所在目录>/local.toml`，**不存在则跳过**。
        传 `""` 表示显式禁用覆盖层（测试隔离用）。
        注意锚定的是**默认配置旁边**而不是 CWD：按 CWD 拼路径会导致
        从别的目录启动时静默读不到个人覆盖（AI3 对比报告「设计一」）。
    env:
        环境变量映射。缺省 `os.environ`。测试里传空 dict 可隔离宿主机环境。
    overrides:
        CLI 覆盖（嵌套 dict），优先级最高。

    异常
    ----
    ConfigNotFoundError
        默认配置文件不存在。
    ConfigSchemaError
        未知键、类型不符、缺少必填字段、`schema_version` 不匹配。
    ConfigValueError
        取值越界、枚举非法、区间反转。
    """
    base = Path.cwd() if root is None else Path(root)
    resolved_default = default_config_path(base) if default_path is None else Path(default_path)
    # A1（AI3 对比报告「设计一」）：local 层锚定到**默认配置所在目录**，
    # 而不是 root/config 或 CWD。否则「从别的目录启动」时会静默读不到个人覆盖，
    # 用户以为生效了、实际跑的是出厂值——这与 D1 的「假阳性」同源。
    # 传 local_path="" 可显式禁用覆盖层（便于测试隔离）。
    if local_path is None:
        resolved_local: Path | None = resolved_default.parent / LOCAL_CONFIG_NAME
    elif str(local_path) == "":
        resolved_local = None
    else:
        resolved_local = Path(local_path)
    env_map: Mapping[str, str] = os.environ if env is None else env

    if not resolved_default.is_file():
        raise ConfigNotFoundError(
            f"默认配置文件不存在：{resolved_default}。"
            "请确认 config/default.toml 已随仓库提供。"
        )

    layers: list[tuple[str, Mapping[str, Any]]] = [
        (SOURCE_DEFAULT, _HARDCODED_DEFAULTS),
        (f"{SOURCE_FILE}:{resolved_default.name}", _read_mapping(resolved_default)),
    ]
    if resolved_local is not None and resolved_local.is_file():
        layers.append((f"{SOURCE_FILE}:{resolved_local.name}", _read_mapping(resolved_local)))
    env_layer = _env_layer(env_map)
    if env_layer:
        layers.append((SOURCE_ENV, env_layer))
    if overrides:
        layers.append((SOURCE_CLI, overrides))

    merged, provenance = deep_merge_with_provenance(layers)
    # 环境变量的值天生是字符串，先按 schema 推断类型再校验
    _coerce_env_values(merged, env_map, provenance)

    assert_known_keys(merged)
    _assert_schema_version(merged)

    return AppConfig(
        meta=dict(_require_mapping(merged.get("meta", {}), "meta")),
        window=_build_window(merged),
        capture=_build_capture(merged),
        input=_build_input(merged),
        humanize=_build_humanize(merged),
        perception=_build_perception(merged, base),
        spatial=_build_spatial(merged),
        tactical=_build_tactical(merged),
        safety=_build_safety(merged),
        loop=_build_loop(merged),
        motion=_build_motion(merged),
        logging=_build_logging(merged, base),
        provenance=provenance,
        root=base,
    )


def _build_motion(merged: Mapping[str, Any]) -> MotionConfig:
    """按 `[motion]` 段构造运动物理参数。

    段缺失时整段走 `MotionConfig` 的默认值（AI3 标定值），
    而不是报错——`[motion]` 是**可选**段，老配置文件不该因此失效。
    """
    raw = merged.get("motion")
    if raw is None:
        return MotionConfig()
    table = _require_mapping(raw, "motion")
    return MotionConfig(
        push_accel=float(_require_float(table.get("push_accel", 1500.0), "motion.push_accel")),
        drag_accel=float(_require_float(table.get("drag_accel", 900.0), "motion.drag_accel")),
        max_speed=float(_require_float(table.get("max_speed", 125.0), "motion.max_speed")),
        speed_percent=float(
            _require_float(table.get("speed_percent", 100.0), "motion.speed_percent")
        ),
        input_delay=float(
            _require_float(table.get("input_delay", 0.025), "motion.input_delay")
        ),
        control_period=float(
            _require_float(table.get("control_period", 0.016), "motion.control_period")
        ),
        velocity_alpha=float(
            _require_float(table.get("velocity_alpha", 0.2), "motion.velocity_alpha")
        ),
        max_sustain_seconds=float(
            _require_float(
                table.get("max_sustain_seconds", 2.0), "motion.max_sustain_seconds"
            )
        ),
        stuck_timeout_s=float(
            _require_float(table.get("stuck_timeout_s", 2.5), "motion.stuck_timeout_s")
        ),
        stuck_eps_px=float(
            _require_float(table.get("stuck_eps_px", 0.004), "motion.stuck_eps_px")
        ),
        escape_reverse_s=float(
            _require_float(table.get("escape_reverse_s", 0.4), "motion.escape_reverse_s")
        ),
        fine_tolerance_px=float(
            _require_float(table.get("fine_tolerance_px", 3.0), "motion.fine_tolerance_px")
        ),
        fine_press_s=float(
            _require_float(table.get("fine_press_s", 0.030), "motion.fine_press_s")
        ),
        fine_release_s=float(
            _require_float(table.get("fine_release_s", 0.045), "motion.fine_release_s")
        ),
    )


def _assert_schema_version(merged: Mapping[str, Any]) -> None:
    """`meta.schema_version` 必须是受支持的整数版本。"""
    meta = _require_mapping(merged.get("meta", {}), "meta")
    version_raw = meta.get("schema_version")
    if version_raw is None:
        raise ConfigSchemaError("配置缺少必填项 'meta.schema_version'")
    version = _require_int(version_raw, "meta.schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ConfigSchemaError(
            f"配置 'meta.schema_version' = {version}，"
            f"但当前代码只支持 {SUPPORTED_SCHEMA_VERSION}；"
            "请迁移配置文件而不是静默继续（语义可能已变化）"
        )


#: 代码内置的最低默认值。**只放不随环境变化的常量**，真正的默认值在
#: `config/default.toml` 里。
#:
#: 注意 `meta.schema_version` **故意不在这里**：它必须由配置文件显式声明。
#: 若在此处兜底，用户删掉这一行后加载器会静默补上当前版本，
#: 「版本不匹配要报错」的防线就被绕过了——而这正是它存在的唯一理由。
_HARDCODED_DEFAULTS: Final[dict[str, Any]] = {
    "meta": {"profile": "default"},
}


# ---------------------------------------------------------------- 导出与审计


def dump_config(config: AppConfig, *, redact: bool = True) -> str:
    """把最终生效配置序列化成稳定 TOML 文本，供审计日志与 doctor 输出。

    `redact=True` 时对敏感键打码。当前没有账号/令牌类配置，保留接口以便将来使用。
    """
    lines: list[str] = ["# MaplePilot 生效配置快照（由 dump_config 生成）"]

    def _emit_table(prefix: str, table: Mapping[str, Any]) -> None:
        scalars = {k: v for k, v in table.items() if not isinstance(v, Mapping)}
        children = {k: v for k, v in table.items() if isinstance(v, Mapping)}
        if prefix:
            lines.append("")
            lines.append(f"[{prefix}]")
        for key in sorted(scalars):
            lines.append(f"{key} = {_toml_scalar(scalars[key], redact=redact)}")
        for key in sorted(children):
            child_prefix = f"{prefix}.{key}" if prefix else key
            _emit_table(child_prefix, children[key])

    _emit_table("", config.meta)
    for name in (
        "window",
        "capture",
        "input",
        "humanize",
        "perception",
        "spatial",
        "tactical",
        "safety",
        "loop",
        "logging",
    ):
        section = getattr(config, name)
        _emit_table(name, _section_to_mapping(section))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 体检接口（A2）


#: 体检项的严重级别。`error` 表示必须修好才能上机，`warning` 表示可以先跑但应尽快处理。
SEVERITY_ERROR: Final[str] = "error"
SEVERITY_WARNING: Final[str] = "warning"


def validate_config(config: AppConfig) -> list[str]:
    """对**已成功加载**的配置做业务完整性体检，返回问题列表（空列表 = 没问题）。

    为什么需要这一层（AI3 对比报告「设计二」）
    -----------------------------------------
    加载期的校验（`ConfigSchemaError` / `ConfigValueError`）只管「结构对不对」，
    结构对但业务上跑不起来的配置是另一类问题，典型如：

    - `spatial.calibration` 没配（未标定 -> `to_world()` 必然抛错）；
    - `input.keymap` 缺关键键位（跑起来会 KeyError）；
    - `perception.onnx_model` 指向的文件不存在。

    这类问题**不该让加载直接失败**（否则连 `--help` 都跑不了），
    但也不能静默放过。因此单独提供本函数，由调用方（doctor / 启动自检）决定
    是打印、是中止、还是忽略。

    与 AI3 的差别：maplestory-automation 把「必填缺失」和「取值越界」混在同一个
    列表里返回；我们把**取值越界留在加载期抛错**，本函数只报「结构完整但业务未就绪」，
    这样两个层级的责任边界是清楚的。

    返回的每条字符串都形如 `"[error] spatial.calibration: 未标定，to_world() 将拒绝换算"`，
    便于直接打印或写入审计日志。
    """
    problems: list[str] = []

    def _add(severity: str, key: str, message: str) -> None:
        problems.append(f"[{severity}] {key}: {message}")

    # ---- 标定：未标定是最常见的"跑不起来" ----
    if config.spatial.calibration is None:
        _add(
            SEVERITY_ERROR,
            "spatial.calibration",
            "未标定，小地图像素无法换算成 world 坐标（to_world 会抛 NotCalibratedError）。"
            "请用 scripts/calibrate_minimap.py --point 反解后写入 config/local.toml",
        )

    # ---- 键位：缺关键键位会在运行时 KeyError ----
    required_keys = ("left", "right", "up", "down", "jump", "attack")
    missing = [name for name in required_keys if not config.input.keymap.get(name)]
    if missing:
        _add(
            SEVERITY_ERROR,
            "input.keymap",
            f"缺少必需键位 {missing}，运行到对应动作时会因找不到按键而失败",
        )

    # ---- 拟人化档案：键名必须能被 BehaviorProfile 接住 ----
    if config.humanize.enabled and config.humanize.profile:
        try:
            from behavior.input_humanizer import BehaviorProfile
        except ImportError:  # 理论上不会发生；避免 core 硬依赖 behavior
            BehaviorProfile = None  # type: ignore[assignment,misc]
        if BehaviorProfile is not None:
            try:
                BehaviorProfile(**dict(config.humanize.profile))
            except (TypeError, ValueError) as exc:
                _add(
                    SEVERITY_ERROR,
                    "humanize.profile",
                    f"无法构造 BehaviorProfile：{exc}",
                )

    # ---- 模型与模板：文件不存在时只是警告（数据可能还没放进来）----
    for key, path in (
        ("perception.onnx_model", config.perception.onnx_model),
        ("perception.templates_dir", config.perception.templates_dir),
    ):
        if path is not None and not Path(path).exists():
            _add(SEVERITY_WARNING, key, f"路径不存在：{path}")

    # ---- 危险组合：关掉安全确认 + 高动作频率 ----
    if config.safety.require_confirmation is False and config.safety.max_actions_per_second >= 10:
        _add(
            SEVERITY_WARNING,
            "safety",
            f"max_actions_per_second={config.safety.max_actions_per_second} 且未要求人工确认，"
            "首次上机建议降到 5 以下或打开 require_confirmation",
        )

    # ---- 循环：只对"HP 阈值反而低于 MP"这种明显反了的组合告警 ----
    # 默认值是 50/50（两者都取中位），相等是**有意为之**，不算异常；
    # 只有 hp < mp 时才是真的写反了。
    if config.loop.hp_potion_percent < config.loop.mp_potion_percent:
        _add(
            SEVERITY_WARNING,
            "loop",
            f"hp_potion_percent={config.loop.hp_potion_percent} 低于 "
            f"mp_potion_percent={config.loop.mp_potion_percent}，"
            "通常 HP 阈值不应低于 MP 阈值",
        )

    return problems


def _section_to_mapping(section: Any) -> dict[str, Any]:
    """把分块 dataclass 转成可序列化的嵌套 dict（含展平 hold_seconds 等）。"""
    from dataclasses import fields

    result: dict[str, Any] = {}
    for f in fields(section):
        value = getattr(section, f.name)
        if f.name == "keymap":
            result["keymap"] = dict(value)
        elif f.name in {"hold_min", "hold_max"}:
            result.setdefault("hold_seconds", {})[f.name.removeprefix("hold_")] = value
        elif f.name == "calibration":
            if value is not None:
                result["calibration"] = dict(value)
        elif f.name in {"onnx_model", "templates_dir", "audit_path"}:
            result[f.name] = None if value is None else str(value)
        elif f.name == "extra_forbidden_keys":
            result[f.name] = sorted(value)
        elif f.name == "buffs":
            result[f.name] = [dict(item) for item in value]
        elif f.name == "profile" and isinstance(value, Mapping):
            result["profile"] = dict(value)
        elif f.name == "roi":
            if value is not None:
                left, top, width, height = value
                result["roi"] = {"left": left, "top": top, "width": width, "height": height}
        else:
            result[f.name] = value
    return result


def _toml_scalar(value: Any, *, redact: bool) -> str:
    """把 Python 标量渲染成 TOML 字面量（仅供人读，不保证可回读）。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if value is None:
        return '""  # 未设置'
    text = str(value)
    if redact and any(token in text.lower() for token in ("token", "secret", "password")):
        return '"***"'
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
