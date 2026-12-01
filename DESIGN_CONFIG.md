# P0-1 配置体系设计草案（待总监审核）

> 状态：**草案，未落地任何代码**
> 生成：2026-11-28
> 对应任务：P0-1 配置体系构建（`core/config.py` + `config/default.yaml`）
> 前置依据：`DECISIONS.md` ADR-2（战术层统一 world 单位）、ADR-6（窗口识别）、ADR-7（ChronoHelper 参考）

---

## 0. 一句话结论

配置体系要解决的不是"把参数挪到文件里"，而是**「谁有权改什么、改错了会不会静默生效」**。
因此草案的核心是三条：**分层合并 + 严格校验 + 逐键来源留痕**；
并且**安全常量只允许被配置收紧、绝不允许被配置放宽**。

---

## 1. 必须先由您拍板的 1 个技术选型（其余都是实现细节）

### 1.1 配置文件格式：YAML / TOML / JSON

现状事实（**实测**）：
- 本项目 `pyproject.toml` 的运行时依赖里**没有 YAML 库**；
- 虚拟环境 `pip list` 中**没有 PyYAML**（`import yaml` 抛 `ModuleNotFoundError`）；
- `core/README.md` 现行禁令写着「引入第三方运行时依赖（阶段 1 禁止事项）」；
- `tests/test_skeleton.py::test_no_undeclared_third_party_runtime_imports` 会**静态拦截**
  任何未在 `pyproject.toml` 声明的第三方 import（含 `.py` 源码扫描）。

也就是说：**用 YAML 就必须新增一个运行时依赖**，这是需要您点头的事。

| 方案 | 格式 | 新增依赖 | 优点 | 缺点 | 代价 |
| --- | --- | --- | --- | --- | --- |
| **甲（推荐）TOML** | `config/default.toml` | **无**（`tomllib` 是 Python 3.11+ 标准库） | 零依赖；类型严格（字符串/整数/布尔不会互相串味）；本项目已在用（`pyproject.toml`、测试里 `tomllib`）；无隐式类型陷阱 | 只能读不能写（`tomllib` 无 dump，但配置本来就只读）；嵌套表格写法对非程序员略啰嗦 | 小 |
| 乙 YAML | `config/default.yaml` | **新增 PyYAML**（`pyyaml>=6,<7`） | 与 ChronoHelper 一致，可直接照抄它的配置形状；注释友好、层级直观；可读性最好 | 隐式类型陷阱多（`no` 变 `False`、`1.0` 变 float、"2" 变 int）；需要新增依赖并改 CI | 中 |
| 丙 JSON | `config/default.json` | **无**（标准库 `json`） | 零依赖；严格 | 不能写注释（配置项解释只能外置文档）；手改体验最差 | 小 |

**我的推荐：甲 TOML。** 理由按权重排序：

1. **不引入新依赖**是硬约束级的收益——`core` 的 README 明确禁止，破这条要改契约。
2. YAML 的隐式类型对**安全参数**是真实风险：`max_actions_per_second: 8` 与 `"8"` 在
   YAML 里可能变成不同东西，而这类参数直接决定会不会按太快。
3. 项目已有 `tomllib` 使用先例（`tests/test_skeleton.py` 用它读 `pyproject.toml`），
   团队认知成本为零。

**如果您坚持 YAML**（因为要贴 ChronoHelper 的形状），我照做，但需要您同时批准
「新增 `pyyaml` 运行时依赖 + 更新 CI 安装步骤 + 修改 core/README 的禁令措辞」这一整套。

> 下文的骨架按**格式无关**方式写：`load_config()` 内部只有一个 `_read_mapping(path)` 函数
> 依赖具体格式，切换格式只改这一个函数 + 文件名常量。

---

## 2. `config/default.yaml` 结构草案（关键字段）

设计原则：
- **分块扁平**（学 ChronoHelper 的可读性），但**每块对应一个强类型 dataclass**（不学它的松散 dict）；
- 所有距离/范围**一律 world 单位**（ADR-2），不出现像素混用；
- 允许 `null` 表示"未标定/未配置"，且**未配置必须走失败路径**，不许猜默认值；
- 文件本身**不含安全上限**，只含"收紧值"（见 §4）。

```yaml
# ===== 元信息 =====
meta:
  schema_version: 1          # 配置结构版本，加载时校验；不匹配直接报错
  profile: default           # 档案名，便于 A/B 与审计留痕

# ===== 窗口（ADR-6）=====
window:
  title_keyword: 目标客户端     # 唯一识别依据：标题「包含」即可，不用前缀/精确
  prefer_largest: true       # 同关键字多窗口时取客户区最大者（游戏本体 vs 启动器）
  dpi_aware: true

# ===== 截图 =====
capture:
  provider: windows          # windows | mock（测试用）
  target_fps: 20             # 截图线程目标帧率
  roi: null                  # null = 全窗口；否则 {left,top,width,height}

# ===== 输入（执行层）=====
input:
  backend: software          # software | hardware(预留) | vm(预留)
  keymap:                    # 键位映射，替代硬编码
    left: left
    right: right
    up: up
    down: down
    jump: altleft
    attack: shiftleft
    pickup: Z
    potion_hp: "2"
    potion_mp: pagedown
  release_opposite_first: true   # 切向时先松反向键（ChronoHelper 做法，见 ADR-7）
  hold_seconds:
    min: 0.04                # 单次按住时长下界
    max: 0.20                # 上界

# ===== 拟人化（behavior）=====
humanize:
  enabled: true
  seed: null                 # null = 真随机；固定整数 = 可复现（调试/回归用）
  profile:                   # 直接映射 behavior.BehaviorProfile
    path_points: 24
    curvature: 0.28
    key_hold_base: 0.060
    key_hold_sigma: 0.35
    key_interval_base: 0.120
    key_interval_sigma: 0.30
    reaction_median: 0.220
    reaction_sigma: 0.35
    micro_pause_probability: 0.15
    micro_pause_min: 0.020
    micro_pause_max: 0.090

# ===== 感知 =====
perception:
  min_confidence: 0.60       # 低于此值的结果不得触发输入（硬约束 5）
  iou_threshold: 0.45        # 多源融合去重
  onnx_model: data/legacy/model.onnx
  templates_dir: data/legacy/monster_templates

# ===== 空间/标定 =====
spatial:
  minimap_side_px: 200
  fit_mode: contain          # contain | stretch
  calibration:               # 全 null = 未标定 -> 抛 NotCalibratedError（绝不猜）
    origin_x: null
    origin_y: null
    scale_x: null
    scale_y: null

# ===== 战术层（ADR-2：一律 world 单位）=====
tactical:
  attack_range: 120          # world
  safe_distance: 60          # world
  approach_deadzone: 15      # world

# ===== 安全（只能收紧，不能放宽，见 §4）=====
safety:
  mode: CONTROLLED_EXECUTION
  max_actions_per_second: 8  # 代码硬上限 12，配置只能 <= 12
  require_confirmation: false
  kill_switch_hotkey: f12
  extra_forbidden_keys: []   # 只能追加，不能删减基线

# ===== 循环 =====
loop:
  max_iterations: 5          # 代码硬上限 5，配置只能调小
  hp_potion_percent: 45
  mp_potion_percent: 10
  buffs:
    - {key: "=", interval_seconds: 1350, enabled: true}
    - {key: "-", interval_seconds: 150,  enabled: true}

# ===== 日志/审计 =====
logging:
  level: INFO
  audit_path: .tmp/audit.jsonl
```

**刻意不放进去的东西**（避免配置变成后门）：
- 窗口句柄、进程 PID —— 运行时发现，不进配置；
- 安全硬上限（每秒最大动作数、最大迭代数、禁用键基线）—— 只进代码常量；
- 任何绝对路径默认值 —— 相对项目根，由 `resolve_path` 处理。

---

## 3. `core/config.py` 代码骨架（结构 + 关键签名，不含全量实现）

```python
"""core/config.py —— 配置加载、分层合并、严格校验与来源留痕。

设计三条硬原则
==============
1. **失败要响**：未知键、类型不符、越界一律抛错，绝不静默忽略或猜默认值。
2. **只能收紧**：安全相关的上限写在代码常量里，配置只能让它更保守（§4）。
3. **可审计**：每个最终生效的值都记下它来自哪一层（default/file/env/cli）。

格式无关：只有 _read_mapping() 依赖具体文件格式，切换 YAML/TOML/JSON 只改它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Mapping

# ---------------------------------------------------------------- 异常

class ConfigError(Exception):
    """配置相关错误的基类。"""

class ConfigNotFoundError(ConfigError):
    """配置文件缺失（默认文件必须存在；local 覆盖文件可选）。"""

class ConfigSchemaError(ConfigError):
    """结构错误：未知键、缺少必填键、schema_version 不匹配。

    必须带上**完整键路径**（如 'input.keymap.jump'），否则用户无法定位。
    """

class ConfigValueError(ConfigError):
    """取值错误：类型不符、越界、枚举值非法。"""

# ---------------------------------------------------------------- 安全硬上限（只进代码）

#: 每秒最大动作数的**代码硬上限**。配置只能 <= 此值，永远不能放大。
HARD_MAX_ACTIONS_PER_SECOND: Final[int] = 12

#: 循环迭代硬上限（与既有关卡一致：只允许调小）。
HARD_MAX_ITERATIONS: Final[int] = 5

#: 禁用键基线。配置只能追加，不能删减。
HARD_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {"win", "winleft", "winright", "altright", "apps"}
)

# ---------------------------------------------------------------- 分块 dataclass（全部 frozen）

@dataclass(frozen=True, slots=True)
class WindowConfig:
    title_keyword: str = "目标客户端"
    prefer_largest: bool = True
    dpi_aware: bool = True
    def __post_init__(self) -> None: ...   # 校验：keyword 非空、不含通配符

@dataclass(frozen=True, slots=True)
class CaptureConfig:
    provider: Literal["windows", "mock"] = "windows"
    target_fps: int = 20
    roi: tuple[int, int, int, int] | None = None

@dataclass(frozen=True, slots=True)
class InputConfig:
    backend: Literal["software", "hardware", "vm"] = "software"
    keymap: Mapping[str, str] = field(default_factory=dict)
    release_opposite_first: bool = True
    hold_min: float = 0.04
    hold_max: float = 0.20
    def __post_init__(self) -> None: ...   # hold_min < hold_max；keymap 键名在白名单内

@dataclass(frozen=True, slots=True)
class HumanizeConfig:
    enabled: bool = True
    seed: int | None = None
    profile: Mapping[str, float] = field(default_factory=dict)   # -> BehaviorProfile

@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    min_confidence: float = 0.60
    iou_threshold: float = 0.45
    onnx_model: Path | None = None
    templates_dir: Path | None = None

@dataclass(frozen=True, slots=True)
class SpatialConfig:
    minimap_side_px: int = 200
    fit_mode: Literal["contain", "stretch"] = "contain"
    calibration: Mapping[str, float] | None = None   # None = 未标定，调用方必须拒绝

@dataclass(frozen=True, slots=True)
class TacticalConfig:
    attack_range: float = 120.0     # world 单位（ADR-2）
    safe_distance: float = 60.0
    approach_deadzone: float = 15.0

@dataclass(frozen=True, slots=True)
class SafetyConfig:
    mode: str = "CONTROLLED_EXECUTION"
    max_actions_per_second: int = 8
    require_confirmation: bool = False
    kill_switch_hotkey: str = "f12"
    extra_forbidden_keys: frozenset[str] = frozenset()
    @property
    def forbidden_keys(self) -> frozenset[str]:
        """基线 ∪ 追加。配置只能加，不能减。"""
        return HARD_FORBIDDEN_KEYS | self.extra_forbidden_keys

@dataclass(frozen=True, slots=True)
class LoopConfig:
    max_iterations: int = 5
    hp_potion_percent: int = 45
    mp_potion_percent: int = 10
    buffs: tuple[Mapping[str, Any], ...] = ()

@dataclass(frozen=True, slots=True)
class LoggingConfig:
    level: str = "INFO"
    audit_path: Path | None = None

@dataclass(frozen=True, slots=True)
class AppConfig:
    """聚合根：业务代码只接受这一个对象，不接受裸 dict。"""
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
    provenance: Mapping[str, str]      # 键路径 -> "default|file:xxx|env|cli"

# ---------------------------------------------------------------- 加载管线

SOURCE_DEFAULT: Final[str] = "default"
SOURCE_FILE: Final[str] = "file"
SOURCE_ENV: Final[str] = "env"
SOURCE_CLI: Final[str] = "cli"

def load_config(
    *,
    root: Path | None = None,
    default_path: Path | None = None,     # 缺省 config/default.<ext>，不存在则报错
    local_path: Path | None = None,       # 缺省 config/local.<ext>，不存在则跳过
    env: Mapping[str, str] | None = None, # 缺省 os.environ
    overrides: Mapping[str, Any] | None = None,  # CLI 覆盖，点分键
) -> AppConfig:
    """按 默认 -> default 文件 -> local 文件 -> 环境变量 -> CLI 的优先级合并并校验。

    实现步骤（骨架）：
      1. layers = [hardcoded_defaults(), read(default_path), read(local_path)?, env_layer, overrides]
      2. merged, provenance = deep_merge_with_provenance(layers)   # 后层覆盖前层
      3. assert_known_keys(merged)          # 未知键 -> ConfigSchemaError（带路径）
      4. assert_schema_version(merged)      # 不匹配 -> ConfigSchemaError
      5. return build_app_config(merged, provenance)   # 逐块 _parse_xxx + __post_init__
    """
    ...

def dump_config(config: AppConfig, *, redact: bool = True) -> str:
    """把最终生效配置序列化成稳定文本，用于审计日志与 doctor 输出。

    redact=True 时对敏感键（未来的账号/令牌）打码。当前无敏感键，保留接口。
    """
    ...

#: 环境变量命名约定：MAPLEPILOT__INPUT__HOLD_SECONDS__MAX=0.15
#: 双下划线分隔层级，与点分键一一对应；只允许覆盖**已存在**的键。
ENV_PREFIX: Final[str] = "MAPLEPILOT__"

def _read_mapping(path: Path) -> dict[str, Any]:
    """读一个配置文件成嵌套 dict。**这是唯一依赖具体格式的函数。**"""
    ...

def deep_merge_with_provenance(
    layers: list[tuple[str, Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """深合并并记录每个叶子键的来源层。冲突时后者胜。"""
    ...

def assert_known_keys(merged: Mapping[str, Any], schema: Mapping[str, Any] | None = None) -> None:
    """未知键必须报错：拼错的键名若被静默忽略，用户会以为生效了。"""
    ...
```

---

## 4. 关键设计决策（需要您确认的取舍）

### 决策 1：安全参数「只能收紧，不能放宽」

```python
# 代码里写死
HARD_MAX_ACTIONS_PER_SECOND = 12
# 配置里写 8 -> 生效 8；配置里写 50 -> 直接 ConfigValueError，而不是"取 min 悄悄放行"
```

**理由**：如果配置能放宽，那么"改了配置文件导致按太快"就是一条不可审计的事故路径。
报错而不是静默钳制，是因为**静默钳制会让用户以为自己的值生效了**。

**代价**：调参时若写了越界值会直接起不来。这是刻意的——起不来比跑飞好。

### 决策 2：未知键 = 错误，不是警告

```yaml
input:
  hold_second: 0.1     # 少了 s，正确是 hold_seconds
```
→ `ConfigSchemaError: 未知配置键 'input.hold_second'（是否想写 'input.hold_seconds'？）`

**理由**：静默忽略会让用户以为参数生效，实际跑的是默认值——这正是"假阳性"的同一种病
（本轮 D1 修的就是这个病）。

### 决策 3：未标定 = `null`，且必须走失败路径

`spatial.calibration` 全 `null` 时，`build_app_config` 产出 `calibration=None`，
调用方注入 `UncalibratedMinimapMapper`，`to_world()` 抛 `NotCalibratedError`。
**绝不在配置层补一个"看起来合理"的默认标定值。**

### 决策 4：逐键来源留痕（provenance）

```python
config.provenance["input.hold_seconds.max"]  # -> "file:config/local.yaml"
config.provenance["safety.max_actions_per_second"]  # -> "default"
```

**理由**：出事时第一个问题是"这个值到底哪来的"。没有 provenance 就只能靠猜。

### 决策 5：不设全局单例

`load_config()` 只在程序入口调一次，得到的 `AppConfig` **显式注入**给各层。
**理由**：全局单例会让测试之间互相污染（本项目已有 `pytest-cache` 类的环境坑）。

---

## 5. 落地时的接入清单（改哪些文件，避免"写了没人用"）

这一步是本项目的病根高发区（`AGENTS.md` 3.4），因此**先列清楚**：

| 文件 | 改动 | 说明 |
| --- | --- | --- |
| `config/default.toml`（或 .yaml） | **新增** | 上文 §2 的结构 |
| `config/local.toml` | 新增 + 进 `.gitignore` | 个人覆盖，不入库 |
| `core/config.py` | **新增** | 上文 §3 的骨架填肉 |
| `core/__init__.py` | 修改 | 导出 `AppConfig` / `load_config` / `ConfigError` 等 |
| `core/README.md` | 修改 | 阶段状态 + 禁止事项措辞（若选 YAML 需改"禁止第三方依赖"） |
| `tests/test_skeleton.py` | 修改 | `IMPLEMENTED_PACKAGES` 加 `"core"`（否则骨架约束会拦住） |
| `.project/CURRENT_STATE.yaml` | 修改 | `capabilities.core: NO -> YES`，新增 P0-1 段 |
| `tests/test_core_config.py` | **新增** | 见 §6 |
| `pyproject.toml` | **仅当选 YAML 时** | 加 `pyyaml` 依赖 |
| `.github/workflows/ci.yml` | **仅当选 YAML 时** | 无需改（`pip install -e ".[dev,probe]"` 会自动带上） |

> 注意：`tests/test_skeleton.py` 的 `IMPLEMENTED_PACKAGES` 若不更新，
> `core` 仍被当作"纯骨架"，会断言 `core/__init__.py` 不得含任何 import/类/函数，
> 且 `core.__all__ == []`。这是必须同步改的契约点。

---

## 6. 测试计划（先想清楚怎么证明它对，再写代码）

| # | 测试 | 断言 |
| --- | --- | --- |
| 1 | 默认加载 | 无 local、无 env 时，`load_config()` 各字段等于 `config/default.*` 的值 |
| 2 | 未知键 | `input.hold_second` → `ConfigSchemaError`，且错误信息含完整路径 |
| 3 | 类型不符 | `target_fps: "twenty"` → `ConfigValueError` |
| 4 | 越界（放宽） | `max_actions_per_second: 50` → `ConfigValueError`（不是静默取 12） |
| 5 | 越界（收紧） | `max_actions_per_second: 3` → 生效 3 |
| 6 | 禁用键只能追加 | `extra_forbidden_keys: [q]` → `forbidden_keys` 含 `q` 且仍含 `win` |
| 7 | 分层覆盖 | default 8 / local 5 → 生效 5，provenance 指向 local |
| 8 | 环境变量 | `MAPLEPILOT__INPUT__HOLD_SECONDS__MAX=0.15` → 生效 0.15 |
| 9 | 未标定 | `calibration` 全 null → `SpatialConfig.calibration is None`，且 mapper 抛 `NotCalibratedError` |
| 10 | schema_version 不匹配 | `schema_version: 999` → `ConfigSchemaError` |
| 11 | 配置不变量 | `humanize.profile` 能无损构造 `behavior.BehaviorProfile`（防止两处默认值漂移） |
| 12 | 格式无关性 | `_read_mapping` 是唯一格式入口（源码级断言：config.py 内不出现 `import yaml` 之外的解析） |

---

## 7. 明确不做的事（防止范围膨胀）

- **不做**配置写入 / GUI 编辑（ChronoHelper 的 GUI 会整体重写 YAML，我们不做）；
- **不做**热重载（配置只在启动时读一次）；
- **不做**配置继承链 / 模板（`profile` 字段先只做标记，不做多档案切换）；
- **不做**敏感信息加密（当前无账号/令牌类配置）。

---

## 8. 请您拍板的三件事

1. **格式选哪个？** 我推荐 **甲 TOML（零新依赖）**；若您要 YAML，请同时批准新增 `pyyaml` 依赖。
2. **§4 的五个决策是否认可？** 尤其是「安全参数只能收紧不能放宽」「未知键直接报错」这两条最硬。
3. **§2 的字段清单有无增删？** 特别是 `tactical` 段（attack_range / safe_distance / approach_deadzone）
   的 world 数值，以及 `input.keymap` 的键位——这些需要您的游戏实际数据。
