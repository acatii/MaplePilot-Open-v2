# loop

闭环执行层：截图 → 视觉定位 → 换算 → 决策 → 安全校验 → 按键 → **再截图**，
直到误差进入容差或安全停止。MVP 只做「走到目标坐标」，不碰战斗/回城/换线。

## 职责

- 串联 `capture → perception → spatial → decision → input`，并且**每一轮都重新观察**。
- 记录每一步的 `confidence` / `source` / 决策理由 / 移动前后坐标，让闭环可复盘。
- 卡住检测：按键后坐标没变就小跳脱困，而不是像旧版那样按查表时长硬顶。

## 输入

- `CaptureProvider`：给帧（每次循环都重新 `grab`）。
- `SelfLocator`：帧 → 小地图 ROI + 黄点相对坐标（含 confidence / source）。
- `MinimapToWorldMapper`：小地图相对像素 → 地图坐标（**必须由调用方标定**）。
- `RouteStrategy`：当前坐标 + 目标 → 下一步按哪个键、为什么。
- `InputHumanizer`：按键按住时长（可注入 `RandomSource`）。
- `SafetyValidator` + `InputBackend`：所有输入的唯一出口。

## 输出

- `ClosedLoopResult{arrived, stop_reason, iterations, steps, final_world}`。
- `LoopStep`：每一步的 `world` / `dx` / `dy` / `key` / `reason` / `hold_seconds` /
  `world_after` / `stuck` / `jump_key` / `confidence` / `source` / `minimap_x` / `minimap_y`。

## 禁止事项

- 绕过 safety 直接触发输入。
- 在 loop 内重复实现识别或输入细节。
- MVP 阶段实现换线、售卖、定时 Buff（超出 MVP 边界）。
- **实现打怪逻辑**（`decision/` 与 `loop/` 内连相关标识符都不许出现）。
- 用开环时长查表冒充闭环（见下节）。

## 为什么废弃了旧的开环实现

旧版 `runner.py` 是**开环查表**：按路线表逐段走，走完一段就假设角色到了，
中途完全不看屏幕。旧项目 A 的日志里有 4,650 条「防卡住跳跃」警告，
`rename_maps.ps1` 里 4,888 个地图块有 1,237 个 FAILED——这些都是开环累积漂移的账单。

旧实现完整保留在 `loop/route_runner.py`（含 `RouteRunner` / `CharacterLocator`），
只作为历史对照与探针脚本使用，**不再是主入口**。新主入口是 `loop/runner.py`。

## runner.py 硬性安全限制

代码内的常量，不可绕过：

| 限制 | 值 | 说明 |
|---|---|---|
| 循环次数 | `MAX_ITERATIONS = 5` | `LoopLimits` 只允许调小，超过直接抛 `LoopError` |
| 单次按住 | `MAX_KEY_HOLD_SECONDS = 0.2` | humanizer 给出更长时长会被夹紧到 0.2 |
| kill switch | `SafetyValidator` | 触发即 `stop()` 全部后端；运行前触发则零输入 |
| 到达容差 | `DEFAULT_ARRIVAL_TOLERANCE = 2` | 误差 < 2 才算到达，不允许「大概到了」 |

每次输入都经 `validator.enforce(InputAction(...))`，被拦截时抛 `SafetyViolation`，
循环以 `STOP_INPUT_FAILED` 安全停止——绝不静默丢弃。

**低置信度绝不触发输入**（硬约束 5）：定位失败或置信度低于阈值时，
循环以 `STOP_LOCATE_FAILED` 结束，一个键都不按。

## 闭环流程

```
loop:
    if kill switch engaged: stop, 零输入
    fix = locate()                      # 截图 → 小地图 ROI → 角色标记 → 世界坐标
    if |dx| < tol and |dy| < tol: stop, STOP_ARRIVED
    decision = strategy.decide(fix.world, target)
    # 持续按住直到预测停车点越过目标（方案 B，--sustain 开启）
    while 预测停车点(current + v*0.025 + v^2/(2*drag)) 未越过 target:
        sync({decision.key})            # 幂等按住，经 validator.enforce
        sleep(16ms); 重新定位并更新速度估计
    sync(set())                         # 松手，让惯性滑过去
    after = locate()                    # 再截一张图，看真的动没动
    # 卡死判定：时间型 + 必须"已按键"且"位置静止"
    stuck = 本轮无位移 AND 已按键>=2.5s AND 静止>=2.5s
    if stuck: 先按 up 跨台阶（有限次），用完才小跳（keymap.jump = alt），强制下一轮重新定位
    fix = after
```

关键点：**按完键一定重新截图**。开环实现从不验证"按了到底有没有动"，
所以一旦被墙/被卡/被顶回来，它只会继续按同一个键，然后记一条「防卡住跳跃」警告。

### 卡住判定必须看亚像素（实战修复）

**实战现象**：按了 `left`，画面里角色**确实向左移动了**，但程序读到的世界坐标
一直卡在 `(690,-675)` 不变，于是误判卡住、触发了跳跃。

**根因**：世界坐标是**整数**，而 1 个小地图像素 ≈ 16 个世界单位
（实测 `scale≈15.9`）。角色一次微操的亚像素位移（如 0.4 个小地图像素 ≈ 6 世界单位）
在换算取整后完全消失——**只看世界坐标必然误判卡住**。

**修正（2026-11-29 再次重写）**：卡住判定改为**时间型 + 三条件**：

```
stuck = (本轮小地图位移 <= stuck_eps_px)
        AND (已持续输出按键 >= stuck_timeout_s)
        AND (位置静止 >= stuck_timeout_s)
```

三个条件缺一不可，理由分别是：

- **本轮无位移**：这是「卡住」二字的字面含义。若本轮已经动了，无论计时器怎么算都不该判卡。
- **已持续输出按键**：否则「没动」是因为根本没按键，不是卡住。
- **时间型判据（默认 2.5 秒）**：旧实现是「连续 3 轮 x 约 100ms」≈0.3 秒，
  比 AI3 的 `stuck_s = 2.5` 紧 8 倍。角色起步要 86ms 才到满速，
  旧阈值会把正常起步误判成卡死。

另外注意：**位移必须用二维欧氏距离**，不能只看 X。
纵向移动（按 up/down）时小地图 X 本来就不变，只看 X 会把正常上台阶判成卡住。

- `stuck_minimap_shift` 默认 **0.35** 像素，是亚像素量级；
- 小地图只要动了 0.35px 以上，就说明角色**真的在动**，不判卡住、不乱跳；
- `LoopStep.minimap_shift` 记录该值，日志可审计。

### 脱困阶梯：先跨台阶，再小跳

连续按同方向却不动，最常见的原因不是"被墙挡住"，而是**脚下有台阶**。
因此脱困分两级（参考 A 项目的跳跃微操）：

| 次序 | 动作 | 常量 | 说明 |
| --- | --- | --- | --- |
| 第 1 次 | 按 `up` | `DEFAULT_STEP_ESCAPE_KEY` / `stuck_step_escape_limit=1` | 跨越台阶，代价远小于跳跃 |
| 第 2 次起 | 按 `alt` 小跳 | `keymap['jump']` | 台阶策略无效才升级为跳跃 |
| 超过 `stuck_jump_limit` | 触发 kill switch + `STOP_STUCK` | — | 永久卡住，安全停下 |

`LoopStep.escape_kind` 取 `None` / `"step"` / `"jump"`，`ClosedLoopResult`
分别用 `step_escapes` 与 `jumps` 统计，便于区分"跨台阶"和"真跳跃"。

## 分层定位编排（layered_locator.py）

用户要求把定位模块拆成**解耦的分层流水线**（参考 Auto Maple / Micheal-tcy），
避免单点失败拖垮整条链路。三层归属如下：

| 层 | 职责 | 归属 | 失败表现 |
| --- | --- | --- | --- |
| 第一层 | 锁定小地图 UI 窗口 BBox（白色边框） | `perception` | `MinimapFrameNotFound` |
| 第二层 | 角色标记质心 `(px, py)` | `perception` | `SelfMarkerNotFound` |
| 第三层 | 像素 → 世界坐标（**保留**） | `spatial` | `NotCalibratedError` |
| 编排 | 把三层串起来 | **`loop`（本模块）** | 按层冒泡 |

为什么编排在 `loop`：架构硬约束禁止 `perception` import `spatial`
（`test_perception_does_not_import_decision_layers`），也禁止 `spatial` import
`perception`（`test_spatial_does_not_import_input_or_safety`）。只有 `loop` 允许
同时依赖两者，所以编排器放在这里。

```python
from loop.layered_locator import LayeredSelfLocator
from spatial.minimap_map import AffineMinimapMapper, MinimapCalibration

locator = LayeredSelfLocator()                       # 未标定：只有第一/二层可用
lock = locator.lock_minimap(frame)                   # 只跑第一层 -> MinimapLock
fix = locator.locate_marker(frame)                   # 第一+第二层 -> MarkerFix（不换算）
locator.locate(frame)                                # 抛 NotCalibratedError

locator = LayeredSelfLocator(mapper=AffineMinimapMapper(MinimapCalibration(...)))
world = locator.locate(frame)                        # 三层全跑 -> Coordinate(map)
```

**分阶段验收**（用户明确要求"先跑通第一二层，再接入第三层"）：

- `locate_marker(frame)` 只走到第二层，输出稳定的 BBox 与 `(px, py)`，不需要标定；
- `locate(frame)` 才走第三层，未标定时显式拒绝。

实测（真实客户端，12 帧连续采样）：窗口 BBox、内容区 BBox、质心、世界坐标
**各只有 1 个唯一值**，逐字节稳定。

### 统一 Locator 接口与生产接线（本轮）

`ClosedLoopRunner` 不再要求 locator 必须是 `SelfLocator`，而是依赖运行时协议
`LocatorLike`（`locate(frame) -> SelfPosition`）。世界坐标统一由 runner 注入的
`mapper` 换算，适配器只负责"第一层白框 + 第二层质心"，避免两套换算真值。

| 角色 | 类型 | 说明 |
| --- | --- | --- |
| 协议 | `loop.runner.LocatorLike` | `locate(frame) -> SelfPosition` |
| 旧链路 | `perception.self_locator.SelfLocator` | 仍满足协议；保留为诊断器（`diagnose_minimap`） |
| 新链路 | `loop.layered_locator.LayeredSelfLocatorAdapter` | 包装 `LayeredSelfLocator`，`locate` 返回 `SelfPosition` |

接线后生产入口 `scripts/run_closed_loop_probe.py` 使用 `LayeredSelfLocatorAdapter`；
dry-run 增加 `--frames N` 连续采样（感知冒烟）。

## 小地图 → 世界坐标（spatial.minimap_map）

`SelfLocator` 只给**小地图内的相对像素**，绝不猜世界坐标。
换算由 `spatial/minimap_map.py` 承担，默认是 `UncalibratedMinimapMapper`，
任何换算都抛 `NotCalibratedError`；闭环把它翻译成 `STOP_NOT_CALIBRATED`，
零截图、零输入地停下。要真正跑起来，调用方必须提供 `MinimapCalibration`：

```python
from spatial.minimap_map import AffineMinimapMapper, MinimapCalibration

mapper = AffineMinimapMapper(MinimapCalibration(
    origin_x=0.0, origin_y=0.0, scale_x=1.0, scale_y=1.0, flip_y=False
))
```

（`flip_y=False`：实测世界坐标 y 与小地图像素 y **同向、均向下为正**。
详见 `spatial/README.md` 的坐标约定一节。）

## mock 环境验证结论

`tests/test_closed_loop.py` 用 Mock 帧（640x480，小地图 + 会移动的黄点）驱动闭环：

- 从 x=10 走到 x=500（每步 10 单位）：`presses` 全部是 `right`，
  `capture.grabbed == len(presses) + 1`——**按 N 次键就截了 N+1 张图**，闭环成立；
- 把每步位移改成 7 单位仍然收敛，证明不是靠查表算出来的；
- 卡住时先按 `up` 跨台阶，用完之后升级为小跳 `alt`（读 keymap，绝不用 Space——那是 NPC 对话键）；永久卡住则触发 kill switch 后安全停止；
- 定位失败 / 低置信 / 输入被拒 / 未标定 → 全部零输入停止；
- AST 检查：`runner.py` 不 import 任何寻路图/路线表/模板模块。

## 配置接入（wiring.py，P0-2）

### 为什么单独一个模块

`runner.py` 是纯执行逻辑：它接受已构造好的 `capture` / `backend` / `validator` /
`key_state` / `watchdog`，自己不读配置——这样测试能用假对象直接驱动它。

但"谁来读配置、谁来组装"必须有确定的地方，否则每个入口脚本各写一份，迟早漂移。
`loop/wiring.py` 就是那个唯一的地方。

### 分工

| 层 | 职责 |
| --- | --- |
| `core.config` | 读文件、校验、给出 `AppConfig` |
| `loop.wiring` | 把 `AppConfig` 翻译成各层的构造参数 |
| `loop.runner` | 只做执行，不读配置 |

### 用法

```python
from core import load_config
from loop.wiring import wire_runtime
from loop import ClosedLoopRunner

config = load_config()          # 读 config/default.toml + local.toml + env
wiring = wire_runtime(config)   # 一次性装配 backend / validator / key_state / watchdog

runner = ClosedLoopRunner(
    capture=capture,
    locator=locator,
    mapper=mapper,
    backend=wiring.backend,
    validator=wiring.validator,
    key_state=wiring.key_state,
    watchdog=wiring.watchdog,
    strategy=strategy,
)
```

### 三条翻译规则

| 配置项 | 翻译成 | 说明 |
| --- | --- | --- |
| `input.backend` | 后端 kind | 配置用短名（software/hardware/vm），工厂用长名，这里做唯一一次翻译 |
| `safety.max_actions_per_second` | `RateLimitConfig.max_events` | 1 秒滑动窗口 |
| `input.hold_seconds.max` | `WatchdogConfig` 阈值 | 阈值 = 2 × 按住上限，自动受硬上限约束 |

**安全参数只收紧**：`wire_runtime` 构造 `LoopLimits` / `WatchdogConfig` / `SafetyValidator`
时，配置值只能比代码硬上限更保守；超限在 `core.config` 加载期就已抛错。

### 按键状态与看门狗（P0-2）

`runner` 在构造时自建 `KeyStateManager` + `KeyWatchdog`（安全默认），并且：

- `_press` **不再直接调 backend**，改走 `key_state.sync()`——
  这样"按下了什么"永远有唯一事实来源，看门狗也才有东西可查；
- **每轮循环开头**调 `check_watchdog()`；
- **任何结束路径**（`_stop`）调 `release_all()`——退出时留着键按着就是暴走事故。

轴互斥（按左先松右）由 `KeyStateManager` 负责，调用方无需关心。

## 相关文件

- `loop/runner.py`：闭环执行器（主入口）。
- `loop/wiring.py`：配置 -> 运行时依赖的唯一装配点（P0-2）。
- `loop/route_runner.py`：旧开环跑图器（历史对照，非主入口）。
- `tests/test_closed_loop.py`：Mock 帧闭环推演。
- `tests/test_loop_wiring.py`：配置接入链路测试（P0-2）。
- `tests/test_key_state.py`：按键状态与看门狗测试（P0-2）。
- `tests/test_runner.py`：旧开环实现的对照测试（已改为测 `route_runner`）。