# input

执行层：InputBackend 接口与具体后端实现（MVP 默认 software）。

## 职责

- 定义 InputBackend 抽象接口，至少包含 press / release / move / click / stop。
- 阶段 2 提供 SoftwareInputBackend（pydirectinput 实现），所有调用经 InputBackend。
- 预留 HardwareIsolationBackend、VMIsolatedBackend 的接口位置（不实现、不默认启用）。
- factory 按配置创建后端；MVP 下只返回 software，其余配置显式抛 NotImplementedError。

## 输入

- 来自 decision / behavior 的高层输入意图（按键、目标坐标、点击）。
- 来自 safety 的放行结果与 kill switch 状态。

## 输出

- 对目标客户端 目标客户端 的实际输入事件。
- 后端状态与统一停止信号。

## 禁止事项

- 在 input 包之外 import 任何键鼠库（硬约束 2）。
- 业务代码直接调用 pydirectinput。
- MVP 阶段实现硬件隔离或虚拟机后端（硬约束 6，只允许留接口）。
- 绕过 safety 的 validator 直接输入。
- 静默丢弃越界 / 非法输入（必须显式抛错）。
- 静默吞掉底层注入失败（必须抛 `InputInjectionError`，见下节）。

## 公开接口

- `InputBackend`：抽象基类，方法 `press` / `release` / `move` / `click` / `stop`。
- `ScreenBounds`：坐标合法区间 [0, width) x [0, height)。
- `SoftwareInputBackend`：pydirectinput 软件后端，可注入假模块用于测试。
- `create_backend` / `BackendConfig`：配置驱动的后端工厂。
- `InputInjectionError`：底层注入失败（输入未真正进入系统输入流）。
- `read_integrity` / `is_high_integrity` / `IntegrityInfo`：进程完整性级别自检（见下节）。
- `KeyStateManager` / `KeyStateSnapshot`：按键状态管理（P0-2，见下节）。

## 按键状态管理（P0-2）

`InputBackend` 是**无状态**的：它只会 `press(key)` / `release(key)`，
不知道"现在有哪些键按着"，也不知道"按左之前该先松开右"。
把这两件事交给每个调用点自己记，结果就是漏一次、卡一次键。

`KeyStateManager` 负责这两件事：

```python
manager = KeyStateManager(backend, keymap={"left": "left", "jump": "space"})
manager.sync(["left"])            # 按下左；若右正按着，先松右
manager.sync(["left", "jump"])    # 左保持，额外按下跳
manager.snapshot().pressed        # 查询当前按着什么（不可变快照）
manager.sync([])                  # 全部松开
```

### 三条设计原则

| 原则 | 说明 |
| --- | --- |
| **幂等差量同步** | 主接口是 `sync(期望集合)`，不是命令式的 press/release。重复调用不会重复按键，调用方永远不会算错该按还是该松。 |
| **轴互斥** | "左右互斥"抽象成"同一轴只允许一个键按下"。`sync(["right"])` 之后 `sync(["left"])` 的调用序列必然是 `release right` → `press left`。 |
| **快照不可变** | `snapshot()` 返回 frozen dataclass，外部拿不到活引用，就不可能绕过管理器改状态。 |

### 为什么轴互斥用语义名

轴分组是 `{"horizontal": ("left", "right"), "vertical": ("up", "down")}`，
用的是**语义名**而不是物理键名。这样把跳跃键从 `altleft` 换成 `space` 时，
轴互斥逻辑完全不受影响——这是"换键位不改代码"的实现方式。

### 释放失败也必须清状态

`_release` 里如果后端抛错（典型是 kill switch 触发后后端已 stop），
**仍然**把该键从状态里移除。理由：状态若留着，下次 `sync` 会以为这个键还按着，
从而跳过释放——那才是真正的永久卡键。

### 相关的 AI3 事故记录

- `maplestory-opencv-automation` 的释放路径里有一行硬编码：
  `self._key_up(self.up_key)  # 因為一直沒辦法彈起UP，所以直接寫在這裡`。
  这是卡键事故的化石：没有超时机制时，只能在释放路径打补丁。
- `MapleStoryAutoLevelUp-CN` 的注释：`方向键会一直保持按下…等前台切回来
  角色已经在往一个方向暴走`。

超时兜底由 `safety/watchdog.py` 负责，详见该包 README。
对比分析见 `ANALYSIS_INPUT_AI3.md`。

## 注入失败的显式上报（InputInjectionError）

`pydirectinput` 的 `keyDown` / `keyUp` 返回 `insertedEvents == expectedEvents` 的布尔结果，
但这个返回值**曾经被本后端丢弃**，导致注入失败完全静默。现已修正为：

| 底层返回值 | 含义 | 本后端行为 |
|---|---|---|
| `True` | 事件全部注入 | 正常返回 |
| `False` | SendInput 未注入全部事件 | 抛 `InputInjectionError` |
| `None` | 按键名不在 `KEYBOARD_MAPPING` 内，库提前 return | 抛 `InputInjectionError` |

`stop()` 是收尾路径，释放失败只记 WARNING 不抛出，避免掩盖触发 stop 的原始异常。

已知边界：`pydirectinput.moveTo` / `click` **不返回任何值**（内部丢弃了 `SendInput` 的返回），
所以鼠标动作的注入失败在库层面无法被检测，本后端只能保证键盘动作不再静默失败。

## 已知运行约束：Windows UIPI（实测）

本机实测（2026-11-04，真实客户端 `目标客户端-V1.33`）：

```
目标客户端(游戏)     pid=3044   S-1-16-12288   High(提升)
agent(python)     pid=12388  S-1-16-4096    Low
```

微软官方文档（SendInput）原文：

> This function is subject to UIPI. Applications are permitted to inject input only
> into applications that are at an equal or lesser integrity level.
>
> This function fails when it is blocked by UIPI. Note that neither GetLastError nor
> the return value will indicate the failure was caused by UIPI blocking.

**结论：完整性级别较低的进程无法向级别更高的窗口注入输入，事件被系统直接丢弃。**
实测该环境下按 `right` 键 0.45 秒，角色零位移（`character_dx=0`），且返回 `False`。
要注入成功，agent 进程的完整性级别必须 ≥ 目标窗口。

## 完整性级别自检（integrity.py）

注入前的强制前置判定收敛在 `input/integrity.py`，启动第一步读取当前进程的
`TokenIntegrityLevel`，**无论通过与否都打印实测读数**。

### 两个已修的历史 bug（勿回退）

1. **信息类写错**：`GetTokenInformation` 的 `TokenIntegrityLevel` 是 **25**，不是 18。
   18 是 `TokenElevationType`，返回 DWORD 枚举（1=default / 2=full / 3=limited），
   **不是 SID 指针**。把它的缓冲当 `TOKEN_MANDATORY_LABEL` 解引用，等于把一个小
   整数当指针用，后续 `GetSidSubAuthorityCount` 必然失败 → 函数返回 `None` →
   管理员被判成"非管理员"。
2. **未声明 ctypes 签名**：ctypes 默认按 C `int`（32 位）传参，
   `GetCurrentProcess()` 返回的伪句柄 `-1`（`0xFFFFFFFFFFFFFFFF`）被截断成
   `0x00000000FFFFFFFF`，`OpenProcessToken` 直接报 `ERROR_INVALID_HANDLE(6)`。
   必须声明 `restype = wintypes.HANDLE`。

两者叠加的表现就是：明明在 High 管理员终端里，程序坚持说"未达 High"，一个键都不按。

### 诊断外露原则

读取**失败**时绝不静默返回 `None`：必须带 Win32 错误码或异常类型。
成功时同时给出级别名、RID 十六进制、SID 字符串，便于与 `whoami` 的
`S-1-16-12288` 对照。未知 RID 原样显示十六进制，不猜测成某个已知级别
（猜测会把"读数异常"伪装成"级别正常/不正常"，掩盖真实问题）。

### 强制跳过

`scripts/run_closed_loop_probe.py --force-unsafe-execution` 可跳过该检查，
仅用于"终端确已是管理员、只是本机读数异常"的场景。注意这不是"提权"，只是
"跳过自检"：跳过后若级别确实不足，输入仍会被 UIPI 静默丢弃（按键无反应也不报错）。

## 阶段状态

阶段 2（input + behavior 输入层 + safety 骨架）：已实现抽象接口、software 后端与工厂。
阶段 3 收尾（阻塞性前置探针）：补上键盘注入返回值校验，失败抛 `InputInjectionError`。
HardwareIsolationBackend / VMIsolatedBackend 仍只保留接口位置。
后续实现按 Agent任务指令.md 的阶段顺序推进，不得越阶段。
