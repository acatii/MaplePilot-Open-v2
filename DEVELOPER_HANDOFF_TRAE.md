# 开发者交接指南（致 TRAE）

> ## ⚠️ 角色声明 —— 开工前必读
>
> **TRAE 是纯代码写手。**
>
> 1. **严禁自行重构底层。** `perception/`、`knowledge/`、`spatial/` 三个包里的代码是经过真机验证的资产，任何改动都必须先拿到总监书面批准。
> 2. **严禁自行查阅资料。** 不要去 AI3 翻参考实现，不要上网搜算法。所有需要的信息都在总监下发的《技术实现方案》里。
> 3. **必须严格按《实现方案》编写代码。** 方案说什么就写什么。觉得方案有问题，停下来问总监，不要自己改。
> 4. **不写业务架构决策。** 架构、选型、取舍由总监和产品顾问定，你负责把它们变成能跑的代码和测试。
>
> 违反以上任一条，产出会被直接打回。

---

## 一、无价之宝：底层资产清单（绝对不要动）

这一节列的每一个东西，都是踩过坑、跑过真机、有测试兜底的。**你的任务是调用它们，不是改进它们。**

### 1.1 视觉定位 —— `perception/`（当前项目最值钱的部分）

#### `CanvasLibrary` —— 官方小地图模板库

**它是什么**：从参考数据源客户端解包出来的 2188 张官方小地图 PNG（带透明通道），按地图 ID 索引。

**怎么用**：

```python
from perception import CanvasLibrary

lib = CanvasLibrary()              # 自动读 knowledge/maps/beidou_raw/index.json
lib.count                          # 2188
lib.has(101000000)                 # True/False，先判断有没有
entry = lib.entry(101000000)       # 元数据：宽高、世界尺寸、centerX/Y、缩放倍率
canvas = lib.load(101000000)       # numpy (H, W, 4) RGBA，**必须保留 alpha**
```

**绝对不要做的事**：
- 不要用 `perception.load_image()` 加载 canvas。那个函数**故意丢弃 alpha**（源码注释：「不做背景合成」），而 canvas 有 66% 像素完全透明，丢了 alpha 这些区域会变黑，模板匹配直接废掉。**必须用 `lib.load()`**，它内部走 `decode_png_rgba`。

#### `TemplateLocator` —— 模板定位器

**它是什么**：拿 canvas 当模板，在游戏画面上匹配出小地图显示的是 canvas 的哪一段。真机验证置信度 0.92~0.94。

**怎么用**：

```python
from perception import TemplateLocator

locator = TemplateLocator()
result, method = locator.locate_with_fallback(frame_rgb, map_id)

# method 有四种取值：
#   "template"       —— 模板匹配成功（主路径）
#   "white_frame"    —— 该地图没解包，已回退白框检测且成功
#   "no_template"    —— 没解包且白框也失败
#   "low_confidence" —— 有模板但匹配失败（说明"当前不在地图里"，不是"没数据"）

if result:
    result.left, result.top, result.width, result.height
    result.scroll_y            # ← 关键！见下
    result.confidence
```

**`scroll_y` 是什么**：小地图显示的是 canvas 的一个滚动视口，`scroll_y` 表示显示的是哪一段。**这个数字直接编码了玩家的 Y 坐标。**

**坐标反解公式**（重要）：

```
world_y = (scroll_y + window_h/2) × world_h / canvas_h − centerY
```

实测：玩家在地图中部时 `scroll_y=114`，代入得 `world_y=-1937`，地图真实中点 `-1912`，误差 25 world px（约 1.5 canvas 像素）。

**⚠️ 这个公式只在「地图中部」一个点上验证过。** 顶端和底端是否因边界 clamp 而失效，**尚未验证**。总监还没拿到极限测试数据，所以：
- **可以用它做辅助参考**；
- **不能把它当成唯一的坐标来源**；
- 方案里如果要求用它做主定位，先跟总监确认验证状态。

**坐标反解的参考实现在** `scripts/verify_template_locator.py` 的 `_scroll_to_world_y()`，照抄逻辑即可。

#### 已知的坑（都在代码里踩过了，你不用重踩）

| 坑 | 现象 | 现有代码怎么处理 |
|---|---|---|
| ROI 太大 | 把整张 canvas 匹配到场景某块，位置完全错 | ROI 限死 `canvas 尺寸 + 48px`，且不超过画面 30% |
| 切片高度不锁 | 同一段地形对应多个高度/滚动组合，选错 | 先用边框亮度特征估窗口高度，再锁在 ±6px 内搜 |
| 匹配算法选错 | CCOEFF 在真实位置只有 0.73，CCORR 有 0.92 | 用 `TM_CCORR_NORMED`，不要换 |
| canvas 丢 alpha | 透明区变黑，匹配失效 | 用 `lib.load()`，不要用 `load_image()` |

### 1.2 地图数据 —— `spatial/beidou_map.py` + `knowledge/`

**`load_beidou_map(map_id)`** 返回完整的地图骨架：

```python
from spatial import load_beidou_map

data = load_beidou_map(101000000)
data.footholds      # 1203 个平台段（有 x1/y1/x2/y2，判断角色站哪）
data.ladders        # 37 根绳子/梯子
data.portals        # 55 个传送门（有 toMap/toName）
data.mob_spawns     # 28 个刷怪点
data.minimap        # 小地图元数据：world 尺寸、centerX/Y、缩放倍率
```

**数据源是官方客户端解包，不是截图拟合的。** 5364 张地图全部有骨架数据。

**坐标约定（重要，别搞错）**：
- **任何地方都不做 Y 翻转。** 这条是实测结论：1110 个 foothold 逐字段对比参考数据源与 QQ 两份数据，**0 处差异**；且不翻转时 2220/2220 个端点落在 canvas 内。
- 频道顺序：**MaplePilot 全程 RGB**，不是 BGR。只有 `find_white_frame` 内部需要 BGR，调用时显式转换。

### 1.3 物理引擎调用指南 —— 必须实现「运行时自适应校准」

#### 🚨🚨🚨 最高优先级要求：物理参数必须运行时实测，严禁写死或信任 WZ 🚨🚨🚨

**三层不可信，逐层加深：**

| 层级 | 问题 | 后果 |
|---|---|---|
| 第一层 | 写死 `125` / `555` | 面板一变就全错 |
| 第二层 | 用 `125 × 面板%/100` 算 | 只在**官方原版**成立 |
| **第三层** | **私服可以魔改 `Physics.img` 本身** | **连 125/555/2000 都可能不是这个数** |

**我们必须按最坏情况设计：假设 WZ 常量完全不可信。**

理由：本项目跑在**私服**上，服务端/客户端可以任意修改 `Physics.img`
（重力改 3000、移速改 200、跳跃改 700 都是合法的改动）。
**任何依赖 WZ 标称值的计算，都可能与实际行为不符。**

#### 硬性要求：必须实现 `PhysicsCalibrator` 模块

**这是 TRAE 必须交付的核心模块之一，不是可选项。**

模块职责：**在真实游戏里跑几步、跳一次，实测出这台机器/这个服务器的真实物理参数。**

```python
# 要求的接口形态（实现细节由 TRAE 设计，接口语义必须满足）
class PhysicsCalibrator:
    def measure_speed(self) -> CalibratedSpeed:
        """实测当前移速（world px/s），带置信度。"""

    def measure_jump_height(self) -> CalibratedJump:
        """实测当前跳跃高度（world px）与滞空时间。"""

    def measure_acceleration(self) -> CalibratedAccel | None:
        """实测加/减速度（可选，测不出返回 None）。"""

    def to_motion_profile(self) -> MotionProfile:
        """把实测结果转成运动控制器用的参数包。"""
```

#### 测移速的具体方法（置信度：高）

```
前置：站在一段长直平坦平台上（长度 > 400 world px），左右无墙
1. 按住方向键，等 250ms 让速度稳定
2. 记录 (t0, x0)
3. 继续按住，走够至少 300 world px
4. 记录 (t1, x1)
5. v = (x1 - x0) / (t1 - t0)
6. 重复 3 次，取中位数（排除单次异常）
```

**为什么距离要 ≥300 px**：小地图位置是量化的，步长约 15.85 world px。
距离太短时，量化误差可能超过 30%。走 300 px 能把误差压到 5% 以内。

**必须校验**：如果三次测量的极差超过 15%，说明过程中撞到了障碍或
掉下了平台，**本次校准作废，重测**。

#### 测跳跃高度的具体方法（置信度：中）

**优先方案 —— 小地图 Y 追踪**：

```
1. 站在平地上，记录基准 y0
2. 按跳跃键
3. 每帧读取小地图世界 y，记录最小值 y_min
4. jump_height = y0 - y_min
5. 重复 3 次取中位数
```

**分辨率问题（必须知道）**：小地图 1 canvas px = 16 world px。
跳跃 77~116 px 只对应约 5~7 个量化步。
**结果精度约 ±16 px，够用来判「能不能跨过这个缺口」，但不够做精确轨迹。**

**精化方案 —— 屏幕空间追踪**（如果相机垂直死区足够大）：

```
跳跃过程中逐帧记录角色在屏幕上的 y（用已定位的质心）
取屏幕 y 的最小值，换算成 world px
```

**⚠️ 前置验证**：必须先确认「小跳过程中相机不竖向跟随」。
如果相机跟着跳，屏幕空间位移会几乎为 0，这个方法就失效。
**这是【推断】，TRAE 实现前必须先实测相机行为。**

**兜底方案 —— 功能测试**：
找一个已知高度的平台，反复尝试跳上去，二分出能跳过的最大高度差。
慢（每次试跳约 2 秒），但绝对可靠。只在前面两法都失败时用。

#### 测加速度的方法（置信度：低，可选）

```
从静止开始按住方向键，逐帧记录位移增量
增量首次达到最大值的那一刻 ≈ 到达满速
accel = max_speed / time_to_max
```

**60fps 下每帧 16.7ms，到满速只需约 6 帧（100ms），只有 6 个采样点。
精度很差。** 所以这一项是**可选的**——测不出就用 WZ 理论值，但要把
`confidence` 标成 `low`。

#### 校准结果的落地与复用

| 要求 | 说明 |
|---|---|
| **落盘位置** | `config/local.toml`（已被 `.gitignore` 排除，不会进公开库） |
| **必须带元信息** | 校准时间、地图 ID、每次重复的原始测量值、置信度 |
| **允许复用** | 下次启动直接读，不必每次重测 |
| **必须失效重测** | 换地图 / 换装备 / 用加速技能 / 吃加速药 / 用户手动改了面板 |
| **必须能手动重测** | GUI 里给一个「重新校准」按钮 |

#### 校准失败时的处理（**不允许静默兜底**）

```
测不出来
  → 用 WZ 理论值作为初值（125 × 面板% / 100）
  → 但 confidence 必须标成 low
  → 且必须打 WARNING 日志 + 在 GUI 上显式提示「未校准，精度可能不足」
  → 运动控制器要据此采用更保守的策略（例如刹车提前量 +50%）
```

**绝对禁止**：测不出来就悄悄用写死值继续跑，用户完全不知道精度不可靠。

#### 那 WZ 常量还有用吗？

**有，但只作为「初值」和「合理性校验」。**

```python
# ✅ 允许：作为初值
initial_estimate = physics.walk_speed * speed_percent / 100

# ✅ 允许：作为合理性校验
if not (0.5 * initial_estimate <= measured <= 3.0 * initial_estimate):
    raise CalibrationError("实测值与理论值偏差过大，疑似测错了")

# ❌ 禁止：作为最终使用的值
max_speed = physics.walk_speed * speed_percent / 100    # 只能当初值，不能当结果
```

**注意 3.0 倍的上界故意放得很宽**——因为私服魔改幅度不可预测，
校验只用来抓「测量方法本身出 bug」，不用来否定实测结果。

---

#### 以下为「理论参考」，不是运行依据

**⚠️ 从这里到本节末尾的所有公式和数字，只用于三件事：**

1. 给自适应校准提供**初值**（测不出来时的兜底）
2. 给校准结果做**合理性校验**（偏差过大说明测错了）
3. 帮助理解**各参数的物理意义**（知道改哪个能影响什么）

**它们不能直接进入运动控制器的计算路径。运行时的值必须来自
`PhysicsCalibrator` 的实测结果。**

#### 理论公式速查（官方原版参数下的推导）

```
# ── 水平移动 ──
max_speed(px/s)   = walkSpeed × 面板移速% / 100
push_accel(px/s²) = walkForce / CHARACTER_MASS          # 140000 / 100 = 1400
drag_accel(px/s²) = walkDrag  / CHARACTER_MASS          #  80000 / 100 =  800

time_to_max(s)    = max_speed / push_accel
distance_to_max   = max_speed² / (2 × push_accel)
brake_time(s)     = max_speed / drag_accel
brake_distance    = max_speed² / (2 × drag_accel)

# ── 垂直移动（注意是平方关系！）──
jump_speed(px/s)  = jumpSpeed × 面板跳跃% / 100
jump_height(px)   = jump_speed² / (2 × gravityAcc)
jump_air_time(s)  = 2 × jump_speed / gravityAcc
max_fall_speed    = fallSpeed                            # 670，下落终速
```

#### 理论对照表（官方原版假设下）

**这组数字用于对照校验：如果你实测出来的移速和这里差得离谱（比如差 3 倍），
先怀疑测量方法有 bug，再怀疑服务器魔改。**

**水平（移速）**

| 面板移速 | 满速 px/s | 刹车距离 px |
|---|---|---|
| 100% | 125.00 | 9.77 |
| **103%（我们当前实测）** | **128.75** | **10.36** |
| 120% | 150.00 | 14.06 |
| **140%（官方上限）** | **175.00** | **19.14** |

**垂直（跳跃）**

| 面板跳跃 | 起跳 px/s | 跳高 px | 滞空 ms |
|---|---|---|---|
| 100% | 555.00 | 77.01 | 555 |
| 110% | 610.50 | 93.18 | 611 |
| **123%（官方上限）** | **682.65** | **116.50** | **683** |

**从 100% 到 140%，刹车距离翻了近一倍（9.77 → 19.14）。
从 100% 到 123%，跳跃高度涨了 51%（77.01 → 116.50）。**

#### 官方上限（`config.ini` 原文）

```
speedMovementCap = 140    移速上限 140%
jumpCap          = 123    跳跃上限 123%
```

**算的时候要夹紧到这两个上限，不许算出 150% 这种不存在的值。**

#### `speed_percent` / `jump_percent` 从哪来

**它们不在 WZ 里**，是运行时状态（装备 + 技能 + 药水 + 地图效果）。
必须由上层提供，且**可随时更新**。来源优先级：

1. 用户配置（GUI 里手填，最简单，V2 起步阶段用这个）
2. 视觉识别面板（看角色属性面板的移速/跳跃数字）
3. 从装备数据累加（`Character.wz` 的 `incSpeed`/`incJump`，但要知道穿了什么）

**V2 起步阶段建议用第 1 种：GUI 里给两个输入框填移速/跳跃百分比，默认 100。**

#### 三条容易踩的坑

**① 刹车距离必须实时算，不能缓存。**
面板一变，刹车距离立刻变。缓存会导致「换了装备还在用旧值」。

**② 冰面/滑地地图，刹车距离要放大。**
`maxFriction = 2.0`，推断摩擦是倍率。遇滑地图按最坏情况 **放大 2 倍**。

**③ 长距离坠落不能用纯 `½gt²`。**
`fallSpeed = 670` 是下落终速。起跳 555 < 670 所以正常跳不触及，
但从高处掉下来速度会被截断，必须先算何时达到 670。

#### 验证工具

```powershell
# 打印完整对照表
.venv\Scripts\python.exe -X utf8 tools\physics_calc.py

# 查特定面板（模拟换装备后的值）
.venv\Scripts\python.exe -X utf8 tools\physics_calc.py --speed 130 --jump 110

# 逐帧模拟加速/减速曲线
.venv\Scripts\python.exe -X utf8 tools\physics_calc.py --speed 103 --simulate
```

**改任何运动逻辑之前，先用这个脚本算出正确值，再对照你的实现。**

#### 原始常量（`knowledge/physics.py` 提供）

```python
from knowledge import load_physics, CHARACTER_MASS

physics = load_physics()
physics.walk_force      # 140000  推力（力，不是加速度）
physics.walk_speed      #    125  面板 100% 时的满速 px/s
physics.walk_drag       #  80000  阻力（力）
physics.gravity_acc     #   2000  重力加速度 px/s²
physics.jump_speed      #    555  面板 100% 时的起跳初速 px/s
physics.fall_speed      #    670  下落终速 px/s
physics.max_friction    #    2.0  摩擦倍率上限
physics.min_friction    #   0.05  摩擦倍率下限
# 派生量（已按 CHARACTER_MASS=100 换算好）
physics.push_accel      # 1400.0
physics.drag_accel      #  800.0
physics.brake_distance  #    9.77  ← 注意：这是面板 100% 时的值！
physics.jump_height     #   77.01  ← 注意：这是面板 100% 时的值！
```

**⚠️ `brake_distance` 和 `jump_height` 这两个属性只对面板 100% 成立。**
面板不是 100% 时必须自己按上面的公式重算，**不要直接用这两个属性**。

#### 一个尚未定死的参数：角色质量

`CHARACTER_MASS = 100.0` 是**假设值**，不是官方数据（WZ 只给力，不给质量）。

取 100 的理由：让推力/阻力比 `1400/800 = 1.75` 精确等于官方 `140000/80000`。
这个比值决定运动曲线形状，比绝对值重要。

**真实加速度可能在 1400~1500 / 800~900 之间，误差约 10%。**
如果实测发现刹车距离系统性偏大/偏小，改 `CHARACTER_MASS` 即可（改小 → 加速度变大 → 刹车距离变小）。

**决定性实验**：60fps 录像，数「按下方向键到速度不再增加」的帧数。
6 帧（100ms）→ 加速度 1400，质量 100 正确。

#### 深入阅读

完整推导、官方常量原文、每一项的不确定性标注见：
**`docs/PHYSICS_FORMULA_REPORT.md`**（194 行）

### 1.4 输入安全层 —— `input/key_state.py` + `safety/watchdog.py`

**这两个必须用，不能绕过。**

```python
# input/key_state.py
KeyStateManager    # 按键状态机：轴互斥、幂等同步、不可变快照
# safety/watchdog.py
KeyWatchdog        # 死锁看门狗：按住超时就强制释放并记录
```

**`KeyStateManager` 里有一个非常关键的细节，不要简化掉**：
- **复合键（跳+方向）要留 40ms 重叠** —— 先松后按会让游戏收到「先停再跳」，跳跃变成原地跳。
- **反向键（左切右）要留 40ms 间隙** —— 零间隙会被判为同时按下，方向可能不响应甚至卡住。

这两者需求相反，**不能合并成一个「按键间隔」参数**。这是实机反复试错得出的。

### 1.5 配置系统 —— `core/config.py`

```python
from core.config import load_config
cfg = load_config()
```

设计原则：未知键报错、类型不符报错、越界报错，**绝不静默猜默认值**。安全上限写在代码常量里，配置文件只能让它更保守。**保持这个风格，不要为了方便改成宽松模式。**

---

## 二、历史包袱：建议废弃，不要继承

### 2.1 `loop/runner.py` —— 1813 行，整体视为「参考实现」而非「可复用模块」

这个文件能跑，但它是为一个已经放弃的产品形态写的。**新业务层请重写，不要在这上面加东西。**

**具体哪些逻辑不要继承：**

#### ① 物理刹车模型（`use_physical_model`）

- 位置：`loop/runner.py` 第 153~700 行左右，`MotionConfig` / `VelocityEstimator` / `MotionController` / `PositionTracker`
- 状态：`use_physical_model` **默认 False**，物理积分路径从未在真机长跑中验证过
- **废弃理由**：这套模型假设「平地行走有惯性、需要预测刹车距离」。但实际游戏里每次按键只有 40~200ms，位移是离散的，物理积分带来的精度提升远小于引入的复杂度和漂移风险
- **建议**：新方案如果用「按固定时长 + 每帧重新定位」的简单闭环，效果可能更好

#### ② 命令行强制指定目标坐标（`--goal 120,-45`）

- **废弃理由**：这是调试用的接口，不是产品接口。产品形态应该是「启动 → 自动巡逻打怪」，不该让人敲坐标
- **建议**：目标坐标应由上层的巡逻/寻路逻辑生成，不是命令行参数

#### ③ `max_iterations` 硬上限 + 定位失败即终止

- 位置：`run()` 方法，定位失败直接 `return stop(failure)`
- **废弃理由**：零容忍策略下，2 小时运行中只要有一帧被怪物/UI 遮挡就整个任务结束
- **建议**：新方案必须设计「单帧定位失败 → 重试 / 用上一帧惯性推断 / 原地重新搜索」的恢复路径

#### ④ 旧的 `LayeredSelfLocator`（白框 + 质心）

- 位置：`loop/layered_locator.py`
- **废弃理由**：这是 canvas 模板方案出现之前的过渡方案，精度和鲁棒性都不如模板匹配
- **建议**：改用 `TemplateLocator.locate_with_fallback()`。注意它的白框降级路径已经内建，不需要再调 `LayeredSelfLocator`

### 2.2 废弃的 `spatial/` 模块

| 模块 | 状态 | 说明 |
|---|---|---|
| `spatial/graph.py` | 已标 deprecated | 拓扑图，等新方案替换 |
| `spatial/map_stitch.py` | 已标 deprecated | 拼接建图，累积漂移严重（走 100 步必错） |

**注意：不要直接删除这两个文件。** 全项目还有 20+ 处 import 引用它们，删了会连锁报错。等总监安排替换时再动。

### 2.3 测试的处理

- **保留**：`tests/` 下针对 `perception/`、`knowledge/`、`spatial/`、`core/`、`input/`、`safety/` 的测试。这些是底层资产的护栏。
- **可废弃**：针对 `loop/runner.py` 旧行为的测试（如 `test_closed_loop.py` 里验证物理刹车、迭代上限的部分）。重写业务层后这些测试会失去意义。
- **处理方式**：废弃测试时**不要直接删文件**，先跟总监确认，改成 `pytest.skip` 并写明废弃理由。

---

## 三、产品宪法：新业务层的开发方向

这一节是产品层面的硬要求，来自总监和产品顾问，**不是技术建议，是必须满足的验收标准**。

### 3.1 极简 GUI（tkinter）

- 用 **tkinter**，标准库自带，**不要引入 PyQt / PySide / wxPython / Electron**。
- 「极简」的意思是：一个窗口，几个按钮（启动 / 停止 / 状态显示），一个日志框。**不要做多标签页、不要做配置面板、不要做图表**。
- 目标：**普通人双击就能用，不需要命令行，不需要懂标定。**

### 3.2 防站桩巡逻（虚拟网格 + EMA 账本）

**背景**：冒险岛有动态刷怪上限机制——角色站在一个地方不动，该区域的怪物会停止刷新。必须绕整张地图巡逻。

**总监指定的方案方向**：
- **虚拟网格**：把地图切成网格，记录每个格子「上次访问时间」。
- **EMA 账本**：用指数移动平均维护每个格子的「新鲜度」，选最久没去的格子作为下一个目标。
- 巡逻路线应形成环形，且周期要与刷怪刷新时间匹配。

**注意**：具体算法细节等总监下发《实现方案》，这里只说明方向。

### 3.3 默认拟人化

- `behavior/input_humanizer.py` **已实现**：对数正态按键时长、按键间隔、15% 概率微停顿、220ms 反应时间、统一 `RandomSource` 可逐字节复现。
- **关键要求：拟人化必须默认开启。** 现在它是 `loop/runner.py` 的可选参数，默认 `None`，不注入就完全没有拟人化——**这是设计错误，新业务层必须默认打开。**
- **需要新增的**（当前完全空白）：APM 波动、疲劳模型、作息周期、操作失误、长时间停顿（30 秒级）。

### 3.4 生存闭环

**当前完全没有，这是新业务层的核心任务。** 完整闭环应该是：

```
找怪 → 打怪 → 捡物 → 判断该换位置了 → 巡逻到新位置 → 继续
  ↑                                                    ↓
  └──── 血少 / 蓝少 / 背包满 / 死亡 → 回城补给 → 返回 ────┘
```

**当前只实现了「走位」这一环。** 下面这些全部要从零做：

| 环节 | 现状 |
|---|---|
| 怪物检测 | 无（`perception/detector.py` 的 ONNX 检测器写好了，但没接模型） |
| 攻击 | 无（代码里明写「本阶段不做打怪」） |
| 血/蓝监控 | 无 |
| 死亡检测与复活 | 无 |
| 捡物 | 无 |
| 背包满处理 | 无 |
| 回城补给 | 无 |
| 2 小时外层循环 | 无 |

---

## 四、测试门禁

### 4.1 每次提交前必须全部通过

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -X utf8 -m pytest
```

**当前基线**：ruff `All checks passed!`；pytest `1348 passed, 3 skipped`。

**红线：不允许带着失败的测试提交。** 也不允许用 `@pytest.mark.skip` 掩盖真实失败——跳过必须写明理由。

### 4.2 严禁引入重型依赖

**当前固定依赖只有 4 个**（见 `pyproject.toml`）：
- `pydirectinput`（键鼠输入，仅 Windows）
- `onnxruntime`（推理）
- `numpy`
- `opencv-python-headless`

**加任何新依赖前必须先问总监。** 尤其禁止：
- GUI 框架（PyQt / PySide / wxPython / Electron）
- Web 框架（Flask / FastAPI / Django）——`webui/` 目前是空骨架，别急着实现
- 深度学习框架（PyTorch / TensorFlow）——只用 `onnxruntime` 推理
- 任何需要编译工具的包

**有个测试专门盯着这条**：`test_no_extra_packages` 会检查实际安装的包是否恰好等于声明的 4 个。加了依赖它会红。

### 4.3 测试写法约定

- 测试文件放 `tests/`，命名 `test_*.py`。
- 用 `pytest`，不用 `unittest` 的类写法（现有代码风格）。
- 涉及文件系统的测试用 `tmp_path` fixture。
- **不要写依赖真实游戏窗口的测试**（会挂 CI）。真机验证用 `scripts/` 下的探针脚本，人工跑。

---

## 五、项目结构速查

```
${MAPLEPILOT_PROJECT_ROOT}\
├── perception/      视觉：canvas 库、模板定位、白框检测、ONNX 检测器   ← 资产，别动
├── knowledge/       官方物理常量 + 参考数据源数据入口                        ← 资产，别动
├── spatial/         地图骨架、坐标系统、路径图（graph/map_stitch 已废弃）← 资产，别动
├── input/           按键后端、状态机、时序                             ← 资产，别动
├── safety/          看门狗、审计                                       ← 资产，别动
├── core/            配置加载                                           ← 资产，别动
├── behavior/        拟人化（input_humanizer 已实现，其余待补）
├── loop/            ★ 旧业务层，整体重写                              ← 你要重写的
├── decision/        策略层（待定）
├── capture/         截图
├── cli/             ★ 空骨架
├── webui/           ★ 空骨架（FastAPI 方案，暂时别实现）
├── quality/         ★ 空骨架
├── scripts/         探针脚本（人工跑的真机验证）
├── tools/           离线工具
├── tests/           测试
├── docs/            文档
├── config/          default.toml
└── knowledge/maps/beidou_raw/   参考数据源解包数据（index.json 1.2MB + 5364 个地图 JSON）
```

**★ 标记的是你的工作范围。**

---

## 六、开工前自查清单

在写第一行代码之前，确认你能回答：

- [ ] 我知道 `CanvasLibrary.load()` 和 `load_image()` 的区别，以及为什么必须用前者
- [ ] 我知道 `scroll_y` 是什么，以及它的验证状态（只验证了中部一个点）
- [ ] 我知道频道顺序是 RGB 不是 BGR
- [ ] **我知道物理参数必须运行时实测（`PhysicsCalibrator`），连 WZ 常量都不可信——私服可以魔改 `Physics.img`**
- [ ] **我知道测移速要在长直平台走 ≥300 world px 再算 `v=Δx/Δt`，三次取中位数**
- [ ] **我知道测跳跃高度有小地图法和屏幕空间法，后者需先验证相机不竖向跟随**
- [ ] **我知道校准失败时不能静默兜底，必须标 `confidence=low` + WARNING + GUI 提示**
- [ ] **我知道刹车距离必须用实测值实时算，不能缓存、不能写死**
- [ ] 我知道 `KeyStateManager` 里「40ms 重叠」和「40ms 间隙」分别用于什么场景，为什么不能合并
- [ ] 我知道 `loop/runner.py` 哪些部分不要继承
- [ ] 我知道拟人化必须默认开启
- [ ] 我知道加依赖前要问总监，且有个测试在盯着
- [ ] 我知道提交前必须 ruff + pytest 全绿

全部打勾，可以开工。

---

*本文档由 DSH 情报官编写，2026-11-30。如有疑问，问总监，不要自己猜。*
