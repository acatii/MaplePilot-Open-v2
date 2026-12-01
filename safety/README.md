# safety

运行时护栏：validator + watchdog + confirmation + audit。

## 职责

- 阶段 2 实现 validator：kill switch、速率限制、禁止输入白名单。
- **P0-2 实现 watchdog：按键死锁检测与强制释放。**
- 提供人工确认机制（confirmation）。
- 阶段 5 实现结构化审计日志（audit）。

## 输入

- 待执行的输入意图。
- 运行配置与 kill switch 状态。
- 受管辖的 `KeyStateManager`（watchdog 读它的状态做超时判断）。

## 输出

- 放行 / 拦截结果及原因。
- `WatchdogReport`：本次检查强制释放了哪些键、按了多久。
- 结构化审计日志。

## 禁止事项

- 被任何输入路径绕过。
- 静默吞异常。
- 在 safety 内实现业务决策。
- 让看门狗阈值超过 `HARD_MAX_HOLD_SECONDS`（只能收紧，不能放宽）。

## 公开接口

- `SafetyValidator`：`check` 返回 `ValidationResult`，`enforce` 违规时抛 `SafetyViolation`。
- `InputAction`：press / release / move / click / stop 的统一描述。
- `RateLimitConfig`：滑动窗口速率限制（窗口内事件数上限）。
- `FORBIDDEN_KEYS`：系统键禁止输入白名单。
- `KeyWatchdog` / `WatchdogConfig` / `WatchdogReport`：按键死锁看门狗（P0-2，见下节）。

## 按键死锁看门狗（P0-2）

### 为什么需要它

按键是**有状态的物理资源**。程序崩了、逻辑分支漏了、异常被吞了、kill switch
在半途触发——键就永久按在那里，角色朝一个方向一直走，
连续挂机 2 小时的底线直接失守。

AI3 里两家留下了事故记录：

- `MapleStoryAutoLevelUp-CN`：`方向键会一直保持按下…等前台切回来角色已经在往一个方向暴走`；
- `maplestory-opencv-automation`：`self._key_up(self.up_key)  # 因為一直沒辦法彈起UP，所以直接寫在這裡`。

6 个同类项目里**只有 maplebot-limkoaniun 有真正的超时看门狗**——它给每条指令一个
"租约"（`command_timeout_s = 0.75`），租约过期就 `release_all()`。我们抄这个思路。

### 用法

```python
watchdog = KeyWatchdog(manager, config=WatchdogConfig.from_max_hold(0.2))
manager.sync(["left"])
watchdog.observe()            # 记录按下时刻
...
report = watchdog.check()     # 每轮循环调用一次
if report.triggered:
    logger.warning(report.describe())
```

### 三条设计取舍

| 取舍 | 理由 |
| --- | --- |
| **不自己起线程**，由 loop 每轮调用 `check()` | 后台线程在 pytest 里难以确定性清理；"每轮检查"与既有闭环节奏天然对齐；limkoaniun 也是 worker tick 里调 |
| **只释放超时的键**，不动其他键 | 其他键可能正处于正常的按住周期内，全量释放会造成"该按的没按" |
| **阈值跟着按住时长自动走** | 阈值 = 2 × `input.hold_seconds.max`，受 `HARD_MAX_HOLD_SECONDS` 硬上限约束。避免"改了按住时长忘了改看门狗"导致误杀或漏杀 |

### 为什么阈值越界要报错而不是钳制

`WatchdogConfig(timeout_seconds=999)` 会抛 `WatchdogError`，不是静默取 2.0。
理由与 `core/config.py` 的安全参数原则一致：**静默钳制会让用户以为自己写的值生效了**。
阈值放太宽等于没有看门狗，那是最危险的一种"看起来在工作"。

`from_max_hold()` 是例外——它是**构造时**按倍数推导（用户没直接指定绝对值），
所以自动夹到硬上限以内是合理的。两条路径的语义不同，不要混淆。

### 与 loop 的集成

`ClosedLoopRunner` 在构造时自建 `KeyStateManager` + `KeyWatchdog`（安全默认，
调用方无需记得建），并在：

- **每轮循环开头**调 `check_watchdog()`——上一轮若异常退出，键可能还按着；
- **任何结束路径**（`_stop`）调 `release_all()`——退出时留着键按着就是暴走事故。

看门狗触发记录保留在 `runner.watchdog_events` 里供审计。

## 阶段状态

阶段 2（input + behavior 输入层 + safety 骨架）：已实现 validator（kill switch / 速率限制 / 白名单）。
**P0-2：新增 watchdog（按键死锁检测与强制释放）。**
confirmation 与 audit 按阶段顺序在后续实现。
后续实现按 Agent任务指令.md 的阶段顺序推进，不得越阶段。
