# core

运行时、配置、日志、状态机、kill switch。

## 职责

- 提供全局配置加载与校验（只读配置，不硬编码本机路径）。
- 提供结构化日志与统一日志级别。
- 维护运行状态机（IDLE / RUNNING / STOPPED 等状态转移）。
- 作为 kill switch 状态的唯一权威来源，供 safety 与 loop 查询。

## 输入

- 环境变量与配置文件（`config/default.toml` + 可选 `config/local.toml`）。
- CLI 覆盖项（嵌套 dict）。
- 上层包上报的运行状态与错误事件。

## 输出

- 校验后的配置对象 `AppConfig`（不可变、带来源留痕）。
- 体检问题列表（`validate_config`）。
- 结构化日志记录。
- 状态机当前状态与转移事件。
- kill switch 状态查询结果。

## 禁止事项

- 依赖任何上层包（core 是最底层，禁止反向依赖）。
- 直接执行键鼠输入。
- 引入第三方运行时依赖（阶段 1 禁止事项；配置解析用标准库 `tomllib`）。
- 静默忽略非法配置：未知键、类型不符、越界一律报错。

## 已实现：配置子系统（P0-1）

模块 `core/config.py`，设计见 `DESIGN_CONFIG.md`，
选型依据见 `ANALYSIS_CONFIG_AI3.md`（AI3 七个同类项目的横向对比）。

### 分层优先级

```text
hardcoded_defaults < config/default.toml < config/local.toml < 环境变量 < CLI overrides
```

### 三条硬原则

1. **失败要响**：未知键 / 类型不符 / 越界一律抛错，绝不静默忽略或猜默认值。
2. **只能收紧**：安全上限写在代码常量（`HARD_*`）里，配置只能更保守。
   写超限值**报错**，不是静默钳制——静默钳制会让用户以为自己写的值生效了。
3. **可审计**：每个生效值都记录来源层，`AppConfig.source_of(key)` 可查。

### 两层校验的分工

| 层 | 函数 | 管什么 | 失败方式 |
| --- | --- | --- | --- |
| 加载期 | `load_config()` | 结构、类型、越界、未知键、schema 版本 | 抛 `ConfigError` 子类 |
| 体检期 | `validate_config()` | 业务完整性（未标定、键位缺失、文件不存在） | 返回问题列表 |

结构错误必须立刻中止（否则后面全是垃圾数据）；业务未就绪则不该让 `--help` 都跑不了，
由调用方决定打印还是中止。

### TOML 没有 `null`：「键缺失 = 未设置」

| 配置项 | 注释掉之后 | 语义 |
| --- | --- | --- |
| `capture.roi` | `CaptureConfig.roi is None` | 全窗口截图 |
| `spatial.calibration` | `SpatialConfig.calibration is None` | 未标定，必须拒绝换算 |
| `humanize.seed` | `HumanizeConfig.seed is None` | 真随机 |
| `logging.audit_path` | `LoggingConfig.audit_path is None` | 不写审计文件 |

换格式时必须重新确认这条约定：YAML 有 `null`，`key: null` 与「键不存在」是两种写法。

### local.toml 的定位规则

覆盖层锚定在**默认配置旁边**（`default_path.parent / "local.toml"`），不是 CWD 也不是 `root/config`。
理由：按 CWD 拼路径会在「从别的目录启动」时**静默**读不到个人覆盖，
用户以为生效了、实际跑的是出厂值。这是从 AI3 的 `maplebot-sychen` 学到的教训。

传 `local_path=""` 可显式禁用覆盖层（测试隔离用）。

### 校准工具只写 local.toml

契约：`scripts/calibrate_minimap.py` 的产出写进 `config/local.toml`，**不写** `config/default.toml`。
出厂层是唯一事实来源，用户层是个人差异；这样 `git diff` 永远干净，升级不冲突。

## 阶段状态

- 阶段 1（项目骨架）：仅有 `__init__.py` 与 `README.md`。
- **P0-1（当前）**：完成配置子系统 `core/config.py` + `config/default.toml`。
- 待实现：结构化日志、`core/state.py` 状态机、kill switch。
