# spatial

地图图结构、路线数据与坐标模型。

## 职责

- 定义 `Coordinate{value, system: map|viewport}`：坐标**从第一天**就区分坐标系（硬约束 3）。
- 提供 `MapViewport`（含 `offset` 与 `scale`）：map 与 viewport 之间的唯一换算入口。
  非滚轴地图 offset = (0, 0)；scale 表示 1 个地图单位 = 几个视口像素（默认 1，不猜真实比例）。
- 加载 A 项目录制的路线 JSON，转换为 `RouteStep` / `RoutePath` / `Route`。
- 在地图图结构上做路径搜索（`graph.py`）：路线点串联成图，Dijkstra 求最短路径。
- 把小地图内相对像素换算成地图坐标（`minimap_map.py`）：只提供接口与仿射实现，
  未标定时一律抛 `NotCalibratedError`。

## 输入

- A 项目的路线 / 地图 JSON（可能带 BOM，外层可能多包一层数组）。
- perception 给出的视口坐标。
- `viewport_offset` 与 `scale`（1 个地图单位 = 几个视口像素）。

## 输出

- 带坐标系标识的 `Coordinate`（`@map` 或 `@viewport`）。
- `Route` / `RoutePath` / `RouteStep` 路径序列，供 decision 层消费。
- `PathPlan`（途经点序列 + 总距离），供 loop 逐点推进。

## 禁止事项

1. **禁止无标识坐标**（硬约束 3）：`Coordinate` 的 `system` 无默认值，
   构造时不写坐标系直接抛 `CoordinateError`。
2. **禁止隐式跨系统换算**：`Coordinate` 绝不偷偷加 offset 或乘 scale，
   map↔viewport 必须显式经 `MapViewport`。
3. **禁止跨系统比较**：`distance_to` / `require_same_system` 遇跨系统直接抛错。
4. **禁止在 MVP 阶段实现多地图或滚轴地图**：`MapViewport.require_static()`
   在 offset 非零时抛错，而不是静默继续。
5. **禁止在 spatial 内调用输入后端**：spatial 只算坐标，不按键。
6. **禁止 `eval`**：解析 A 的 JSON 字符串字段只能用 `ast.literal_eval`。

## 阶段状态

**阶段 4 第一部分完成**：`coordinate.py`、`map_view.py`、`route.py`。
**阶段 4 第二部分完成**：`graph.py`（路线图 + Dijkstra 寻路）。
**阶段 4 第三部分完成**：`minimap_map.py`（小地图像素 -> 世界坐标标定接口，默认未标定即拒绝；
另提供 `estimate_calibration` 从地图 bounds 估算、`solve_calibration` 用实测点反解）。

**2026-11-28 扫尾轮**：`map_stitch.py`（拼接建图核心逻辑从
`scripts/build_map_prototype.py` 正式落地）。此前该原型在 `scripts/` 里验证通过、
但 `spatial/` 一行未改，是 `AGENTS.md` 3.4 点名的病根；现已消除。

## 拼接建图（map_stitch.py）

把多帧画面按累积位移铺到同一张画布上，用 `cv2.phaseCorrelate` 估位移、
羽化加权融合消接缝。

```python
from spatial.map_stitch import stitch, write_png

canvas, steps = stitch([frame_a, frame_b, frame_c])  # 输入 (h,w,3) uint8 RGB
for step in steps:
    print(step.dx, step.dy, step.response, step.accepted)
```

**两类掩码，用途严格分开**（ADR-4 / ADR-5）：

| 常量 | 内容 | 用在哪 |
| --- | --- | --- |
| `UI_MASKS` | 小地图 / 任务告示 / 计时 / 快捷栏 | **估计位移时**屏蔽（它们帧间恒定，会把位移拉向 0） |
| `SCREEN_FIXED_MASKS` | 角色 / 鼠标指针 | **只在合成时**跳过后续帧；绝不参与位移估计 |

> 实测：若把 `SCREEN_FIXED_MASKS` 也用于位移估计，会在两帧同一屏幕位置造出
> "静止结构"，把相关性峰值拉到 `dx=0`（合成帧上 dx 从 -100 变成 0）。
> 角色位置也必须**实测**：实测在 (749,520)，不是屏幕正中心 (640,360)。

**依赖边界**：本模块只依赖 `numpy` + `cv2`，不 import
`capture` / `perception` / `loop` / `input` / `safety`，
输入是裸 `numpy` 数组而不是 `Frame` 对象——正是为了不反向依赖 capture。

## 小地图 -> 世界坐标标定（minimap_map.py）

### 第三层：`coordinate_stage.py`（分层流水线的坐标换算层）

用户明确要求**保留坐标转换（小地图→世界坐标），这是全局决策的基础**，
只是要把"锁定小地图"与"找角色标记"解耦。因此本层是分层流水线的第三层：

```text
perception.self_locator.MarkerFix (px, py)  --[CoordinateStage]-->  Coordinate(map)
```

职责边界：

- **只做纯数学换算**，不做任何像素处理，因此可完全脱离 OpenCV 单测；
- 未标定时注入 `UncalibratedMinimapMapper`，一律抛 `NotCalibratedError`；
- 用**鸭子类型**校验入参（只要求对象有 `px` / `py` 两个浮点属性），
  避免 `spatial` 反向 import `perception` 造成循环依赖、破坏分层。

```python
from spatial.coordinate_stage import CoordinateStage, default_coordinate_stage
from spatial.minimap_map import AffineMinimapMapper, MinimapCalibration

stage = CoordinateStage(AffineMinimapMapper(MinimapCalibration(...)))
world = stage.to_world(marker_fix)   # -> Coordinate(system="map")

default_coordinate_stage()           # 未标定版本，to_world 一律抛 NotCalibratedError
```

换算公式（`flip_y=False`，实测 y 同向）：

```text
world_x = origin_x + px * scale_x
world_y = origin_y + py * scale_y
```

注意 `px / py` 是**小地图内容区**内的相对像素（`MarkerFix.content` 的坐标系），
不是整个 UI 窗口——比例尺只对地图内容区有意义，把标题栏高度算进去会整体偏移。

### 为什么换算层在 spatial 而不在 perception

`perception/self_locator.py` 只负责在小地图画面内找"我方标记"，
它输出的是**小地图内的相对像素**——一种没有坐标系标识的原始量。
项目规则禁止 3 要求 perception 内不做决策、不依赖 spatial；
硬约束 3 要求任何坐标必须带 `system: map|viewport` 标识。
一旦让 perception 自己去换算，就等于让感知层私自发明坐标系，
并且把"像素"和"地图坐标"两种量纲混在一起——这正是硬约束 3 要禁止的事。

所以分工是：**perception 只给像素，spatial 独占坐标系知识**。
换算器 `MinimapToWorldMapper` 输出的一定是 `Coordinate(... system="map")`，
像素永远不以"看起来像坐标"的身份流出本层。

### 默认未标定即拒绝，绝不猜

小地图的原点、比例与 y 轴方向取决于客户端 UI 缩放与截图方式，
只能由用户实测提供，代码无从推断。因此默认实现是
`UncalibratedMinimapMapper`：`to_world` / `to_minimap` 一律抛
`NotCalibratedError`，错误信息明确写"需要用户提供坐标系标定"。

宁可让闭环在这一步显式失败，也不给出一个"差不多"的坐标——
猜错会让角色走向错误的地图位置，比明确报错危险得多。

### 接口

```python
calibration = MinimapCalibration(
    origin_x=...,   # 小地图 (0, 0) 对应的 world x
    origin_y=...,   # 小地图 (0, 0) 对应的 world y
    scale_x=...,    # 1 个小地图像素 = 多少 world 单位（必须 > 0）
    scale_y=...,
    flip_y=...,     # 仅当 world y 与 小地图 y 反向时才置 True；实测王冠之地为 False
)
mapper = AffineMinimapMapper(calibration)      # 或 UncalibratedMinimapMapper()
world = mapper.to_world(pixel_x, pixel_y)      # -> Coordinate(system="map")
pixel = mapper.to_minimap(world)               # -> (float, float)，只接受 map 坐标
mapper.calibrated                              # -> bool
```

### 双维度标定（按 地图 x 内容区尺寸）

小地图尺寸是**地图属性**，且同一地图内可随 UI 缩放变化（实测同一地图同时出现
124x85 与 240x164）。用 canonical scale 换算 240x164 会得到越界坐标
（world y=545，地图上界 240）。因此标定按三键索引：(map_id, content_W, content_H)。

```python
table = CalibrationTable()
table.add(MinimapCalibration(
    origin_x=..., origin_y=..., scale_x=..., scale_y=..., flip_y=False,
    map_id="神秘岛 - 王冠之地", content_width=240, content_height=164,
    evidence=CalibrationEvidence(
        frames=14, residual_px=0.0, measured_at="2026-11-08",
        source="solve_calibration + 已知平台参考点",
        role_visible_position="平台 #5 左侧",   # 必填字段，可为空字符串但必须存在
    ),
))
mapper = AffineMinimapMapper(table, map_id="神秘岛 - 王冠之地", content_size=(240, 164))
world = mapper.to_world(px, py, content_size=(240, 164))   # 尺寸不符 -> NotCalibratedError
```

- 缺记录 -> NotCalibratedError（消息列出该地图已标定尺寸）；
- 缺 evidence（含 role_visible_position）/ 重复主键 -> MinimapMapError；
- 换算结果越出地图 bounds -> CoordinateOutOfBounds；
- 旧式单条 MinimapCalibration(...)（不带 map_id/尺寸/evidence）仍可用，行为不变。
### 传送门图标偏移（实测）

小地图上传送门图标的质心与地图 JSON 坐标 (-863,-29) 对应的像素位置有约 0.76px 独立偏移
（x 方向约 12 world）。这是游戏 UI 渲染特性，不是标定参数误差。
若导航目标为传送门，需在目标坐标上加此偏移量；走平台/绳子则不需要。

### 标定参数怎么算（estimate_calibration / solve_calibration）

默认 mapper 仍然是 `UncalibratedMinimapMapper`——**代码不会凭空编一个标定值当默认**。
但标定值本身是可以从已知量推出来的：地图的世界坐标范围从解包 JSON 算得出，
小地图的像素边长从截图里量得出，比例与偏移就是确定的。

**方式一：从地图 bounds 估算（`estimate_calibration`）**

设小地图可用边长 `u`（= 物理边长 − 2×内边距），地图跨度 `sx`/`sy`：

```
stretch（默认，拉伸填满，x/y 各自独立缩放）
    scale_x = sx / u
    scale_y = sy / u
    origin_x = min_x - inset * scale_x
    origin_y = min_y - inset * scale_y

contain（等比缩放，短边留黑边，scale_x == scale_y）
    scale  = max(sx, sy) / u
    pad_x  = inset + (u - sx/scale) / 2
    pad_y  = inset + (u - sy/scale) / 2
    origin_x = min_x - pad_x * scale
    origin_y = min_y - pad_y * scale
```

推导依据：小地图左上角 `(0,0)` 对应地图左上角 `(min_x, min_y)`，
右下角 `(u,u)` 对应 `(max_x, max_y)`，代入 `world = origin + pixel*scale` 即解出。

**坐标约定（实测修正，2026-11）**：世界坐标 y **向下为正**，与小地图像素 y 同向，
因此结果恒为 `flip_y=False`。三种独立实测一致：

| 证据 | flip_y=False | flip_y=True |
| --- | --- | --- |
| 地形轮廓 chamfer 距离 | 0.280 px | 3.953 px |
| 平台栅格命中率 | **95.3%** | 49.0% |
| 全图渲染互相关得分 | **0.4538** | 未进入前列 |

叠加渲染也能直接看出来：`flip_y=True` 的多边形整体上下颠倒、横穿地形；
且它会把横贯全图的底部地面平台排到小地图顶部，与截图（地面在下方）矛盾。
早期文档写的"世界 y 向上为正"是错的，已按实测更正。

`scripts/calibrate_minimap.py` 就是这套公式的命令行封装：

```
.venv/Scripts/python.exe scripts/calibrate_minimap.py
```

当前王冠之地实测：`bounds = x[-940, 940] y[-866, 240]`（1880 × 1106）。
注意**真实小地图内容区只有 124x85 px**（不是 200x200，也不是文档早先写的 518x518），
且它是整张地图的一个**局部窗口**——原点在 JSON y 下界之外，所以 bounds 拉伸公式
只是近似，实测值以 `solve_calibration` 反解（或 chamfer 拟合）为准：

```
scale_x=16.0887  scale_y=15.8969
origin_x=-1002.09  origin_y=-1086.20
flip_y=False
```

`estimate_calibration` 的 bounds 公式仍保留作为**初始估计**，适合小地图确实覆盖
整张地图的情形。

**方式二：用实测参考点反解（`solve_calibration`，唯一严谨的微调方式）**

在小地图上点几个已知世界坐标的位置，给 `(px, py, world_x, world_y)`：

```
world_x = origin_x + px * scale_x
world_y = origin_y - py * scale_y
```

x 与 y 各自独立，因此**对角两点即可解出完整仿射**；给更多点则做最小二乘，
并返回最大残差用于判断标定质量（残差 > 1 说明点标错了，或小地图有非线性畸变）。

```python
calibration, residual = solve_calibration([
    (0.0, 0.0, -940.0, 240.0),
    (200.0, 200.0, 940.0, -866.0),
])
```

⚠️ 估算值必须经实测校验才能用于真实闭环：
"小地图是否显示整张地图""有没有内边距"这两件事代码无从判断。
闭环在未标定时以 `STOP_NOT_CALIBRATED` 零输入停止。

换算公式（`flip_y=False`）：`world = origin + pixel * scale`；
`flip_y=True` 时 y 分量取反。world 坐标是整数，正向换算按四舍五入取整，
往返误差上限为 `0.5 / scale` 个小地图像素；反向换算严格取正向之逆。
`to_minimap` 只接受 map 坐标，传 viewport 坐标直接抛 `MinimapMapError`。

## 图搜索（graph.py）实测结论

建图规则：
- **walk 边**：同一条路线内相邻点，双向，权重 = 欧氏距离。平台是一串横排点，
  绳子是一串竖排点，这条边就是真实可行走结构。
- **jump 边**：`jumpup` 点的 `rope_top` 连到该坐标上的节点，双向
  （向上是抓绳、向下是落回平台，跑图探针需要原路返回）。

为什么用 Dijkstra 而不是"坐标最近的路径点贪心串联"：
贪心串联在两条平行平台之间会跳线（从下层平台直接连到上层平台），
Dijkstra 权重非负且带跳转边，能保证拿到真正的最短路径，
不可达时明确报 `GraphError` 而不是给出错误路径。

真实地图（`王冠之地-新.json`）实测：
- 234 个节点、598 条边（454 walk + 144 jump）；
- 7 条路线自身首尾全部可达；
- 从最底层 `(43,59)` 到最上层 `(65,11)` 距离 196.3，途经 3 个 jumpup；
- 超出吸附容差（默认 20 个地图单位）时拒绝吸附并报错，不硬猜。

**jumpup 语义实测（重要）**：`jumpup` 点的 `rope_top` 直接指向**目标平台**上的点，
不是绳子路线起点。例如 `(91,28)` 的 `rope_top = (98,11)`，而 `(98,11)` 是
`path[2]` 平台的首点；同一 `rope_top` 被同一平台上的 12 个 jumpup 点共享。
绳子路线（`path[4]/[5]/[6]`）是独立竖直路径，末端 `(98,23)/(66,39)/(102,55)`
不与任何平台共坐标，是悬空末端。

## 路线 JSON 实测 schema

文件：`data/legacy/王冠之地-新.json`（40997 字节，无 BOM，gitignored 不入库）。

```
顶层：[[path, path, ...]]      <- 多包一层数组（本转换器自动下钻）
path：{"path_type": "platform"|"rope", "points": [...]}
point：{"position": [x, y], "action": "...", "connection": null|{...}}
```

- `position` 是 **map 坐标系**的整数坐标（非视口像素）。
- `action` 实测四种：`platform`(159) / `jumpup`(36) / `rope`(33) / `combine`(6)。
- `connection` 两种形态：
  - `{"rope_top": [x, y]}`：jumpup 点挂的绳子顶端（36 处）；
  - `{"left": "[(x,y),...]", "right": "[(x,y),...]"}`：combine 点的左右接近路径，
    **值是字符串不是数组**（A 项目的历史遗留），转换器用 `ast.literal_eval` 解析。
- 实测规模：7 条 path（4 platform + 3 rope）/ 234 个 point / 坐标范围 x∈[43,118] y∈[7,60]。

未知字段不丢弃也不猜语义：记录进 `Route.unknown_fields` 并写 WARNING 日志。
