# perception

多源融合感知：ONNX 推理 + 模板匹配 + 融合。

## 职责

- 输出统一的 `Detection` 结构：`bbox`、`label`（class）、`confidence`、`source`。
- 按 `confidence` 融合多源结果，低置信结果不进入决策。
- 对外暴露模型实测 IO 元数据（`ModelInfo`），供上层与审计核对。

## 输入

- capture 提供的截图帧（`Frame`，uint8 RGB）。
- `data/legacy/model.onnx`（A 的模型，**不纳入版本库**，见 `.gitignore`）。
- 模板图像（由调用方显式传入或显式指定目录，禁止硬编码本机路径）。
- `data/legacy/monster_templates/` 下的模板文件（**不纳入版本库**）。

## 输出

- `Detection`：`bbox`（`BoundingBox`）+ `label` + `confidence` + `source`。
- `Fusion` 统计：收到 / 丢弃（低置信 / 无置信 / NMS 抑制）/ 保留 的数量与来源分布。

## 禁止事项

- 在 perception 内做决策（硬约束 5、project_rules 禁止 3）。
- 低置信结果直接触发任何输入。
- 输出不带 `confidence` 或 `source` 的结果。
- MVP 阶段引入 YOLO 实现（硬约束 6，只允许留接口）。

## 阶段状态（阶段 3：已实现）

已实现文件：

| 文件 | 职责 |
| --- | --- |
| `template.py` | **主力感知源**：NCC 模板匹配（积分图 + FFT），输出同结构 `Detection` |
| `image_io.py` | 极简 BMP + PNG 解码（struct + zlib + numpy），把模板文件读成 RGB ndarray |
| `detector.py` | 加载 ONNX、预处理、CTC 解码；`detect()` 的 bbox 映射**已废弃**（见下） |
| `fusion.py` | 按置信度过滤 + 同标签 IoU 抑制，输出融合结果 |
| `self_locator.py` | **分层**小地图定位：第一层白色 UI 边框锁定 BBox（首选），内容区按外框**比例**切割（支持小地图缩放），梯度兜底**默认关闭**；第二层实心度主判据 + 色相辅助质心定位。只输出像素，不换算世界坐标 |

### 感知源优先级（阶段 3 定论）

| 源 | `source` | 状态 | 说明 |
| --- | --- | --- | --- |
| 模板匹配 | `template` | **可用，主力** | 用 `data/legacy/monster_templates/` 的 3354 个真实怪物模板；实测贴回原位得分 1.0000 |
| ONNX | `onnx` | **已废弃** | 模型无检测头且分类头退化，`detect()` 的 bbox 不是目标框 |

### ⚠️ `detect()` 废弃说明（用户裁定，2026-11-03）

`OnnxDetector.detect()` 曾把「bbox」定义为 CTC 时间步对应的**横向列区间 × 整帧高度**。
该映射虽然由实测结构推导得出，但对一个已被证实退化的分类器而言，把这个列区间
称为 bbox 等同于**为了满足接口形状而造数据**。

用户裁定：**立即标记废弃，绝不为了接口而造假数据。** 因此：

- `detect()` / `decode_text()` 调用时抛出 `DeprecationWarning`，常量 `DEPRECATED_BBOX_MAPPING` 说明原因；
- 保留实现仅为兼容历史调用与探针复现，**任何消费方不得把该 bbox 当作真实目标位置**；
- 阶段 3 的感知改以 `TemplateMatcher` 为主力。

### 模板匹配性能

原逐点纯 Python NCC 在 1280×720 帧 + 28×18 模板上实测 **26.49 s/次**，无法用于闭环。
改为「积分图算局部均值/方差 + FFT 算互相关」后实测 **0.24 s/次**（提速约 110 倍），
且与逐点算法在贴回原位的合成帧上等价（得分 1.000000000，位置精确）。

在**真实客户端帧**（1280×720，hwnd 66834，`目标客户端-V1.33`）上对 4 个真实怪物模板
跑 `match_all` 实测 **0.722 s**；4 个模板贴回自身位置全部得分 **1.0000**、位置精确命中 (400, 200)。
真实帧上 0 命中（阈值 0.95）符合预期——客户端停在登录界面，画面里本来就没有怪物。

### 模板库实测清单（用户替换后的真实数据）

| 项目 | 实测值 |
| --- | --- |
| 文件总数 | 3355（其中 1 个为 **0 字节损坏文件**：`Angry Frankenroid/attack1_1.png`） |
| 目录结构 | 两层：`monster_templates/<怪物名>/<动作名>.png`，**398 个怪物子目录，根目录 0 个文件** |
| 实际格式 | **2553 个真 PNG**（`89 50 4e 47`）+ **801 个 BMP**（`42 4d`）；扩展名统一是 `.png`，格式只能按内容判定 |
| PNG 参数 | 全部 `colortype=6`（RGBA8）、`bitdepth=8`、`interlace=0`（非隔行）；行过滤器实测全为 `filter=1`（Sub） |
| PNG alpha | 全局最小 alpha = **17**，**不存在全透明像素**（2553 张全部检查过） |
| BMP 参数 | 全部 `hdr=40 / 24bpp / compression=0 / bottom-up` |
| 尺寸范围 | 最小 5×4，最大 1277×377 |
| 全量加载 | `load_templates` 递归加载成功 **3354** 个（跳过 1 个损坏文件），耗时 **69.3 s**，398 个目录全覆盖、名字唯一 |

---

# model.onnx 实测 IO 记录（阶段 3 探针，死命令产出）

以下全部为**真实执行**得到的原始结果，探针脚本见提交说明；未做任何推测填充。

## 运行环境

```
onnxruntime: 1.31.1
providers:   ['AzureExecutionProvider', 'CPUExecutionProvider']
model size:  10894465 bytes
metadata:    producer_name='pytorch'  graph_name='main_graph'
```

## 输入张量

```
INPUT[0]  name='input1'  shape=[1, 3, 64, 'image_wdith']  type='tensor(float)'
```

| 项 | 值 |
| --- | --- |
| 名称 | `input1`（注意：图中变量名拼写为 `image_wdith`，原文如此，非笔误修正） |
| 形状 | `[1, 3, 64, image_wdith]` |
| 布局 | **NCHW**（N=1, C=3, H=64, W 动态） |
| 高度 | **64**（固定） |
| 宽度 | **动态**，实测最小可用 W=4 |
| 数据类型 | `tensor(float)`（float32） |
| 预处理约定 | RGB → 归一化到 [0, 1]，即 `uint8 / 255.0` |

## 输出张量

```
OUTPUT[0] name='output'  shape=['Transposeoutput_dim_0', 'seq']  type='tensor(int64)'
```

| 项 | 值 |
| --- | --- |
| 名称 | `output` |
| 形状 | `['Transposeoutput_dim_0', 'seq']`，运行期实际为 `(1, seq)` |
| 数据类型 | `tensor(int64)` |
| 语义 | **每个时间步的类别索引**（图末尾就是 `ArgMax`，模型不返回概率） |
| seq 公式 | `seq = floor(W / 4) + 1` |

实测 seq 与输入宽度的对应关系（真实运行）：

| W | 16 | 32 | 64 | 128 | 256 | 320 | 640 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seq | 5 | 9 | 17 | 33 | 65 | 81 | 161 |

## 类别数

**11 类。**

依据（真实读取 initializer）：

```
fc.weight   (11, 768)
fc.bias     (11,)
```

## 图结构（实测算子序列）

```
Conv ×7 + Relu ×7 + MaxPool ×4   （H 64→3，W 下采样 4 倍）
  → Transpose
  → LSTM（hidden 384，双向）
  → Reshape
  → Gemm（11 类分类头）
  → Reshape (seq, 1, 11)
  → ArgMax(axis=2)
  → Transpose(perm=0) → output
```

图中出现的全部算子类型：

```
['ArgMax', 'Concat', 'Constant', 'ConstantOfShape', 'Conv', 'Gather',
 'Gemm', 'LSTM', 'MaxPool', 'Mul', 'Relu', 'Reshape', 'Shape',
 'Transpose', 'Unsqueeze']
```

**没有** `NonMaxSuppression`、**没有** `RoiAlign` —— 即本模型**不含目标检测头**。

## 置信度来源

模型本身只输出 `int64` 索引，不含概率。`detector.py` 在**内存中**把 `ArgMax` 之前的
logits 张量 `/Reshape_2_output_0` 追加为图输出（**不改动磁盘上的 model.onnx**），
再对该张量做 softmax 得到真实置信度。该能力依赖可选依赖 `onnx`（`pip install -e ".[probe]"`）；
未安装时 `confidence` 为 `None`，由 `Fusion` 一律丢弃，绝不进入决策。

## ⚠️ 阻塞性发现：该模型不是目标检测模型，且分类头已退化

**1. 结构上无法产出 bbox。**
输出是 `int64` 类别索引序列，图中无任何回归分支 / objectness / NMS。
因此 `detector.py` 把 `bbox` 定义为「该字符在帧内的横向列区间 × 整帧高度」，
这是由实测时间步对齐推导出的映射，**不是**目标框。

**2. 行为上对输入完全不敏感。**
9 种语义完全不同的输入（全黑、全白、均匀灰、均匀噪点、水平条纹、垂直条纹、
棋盘、纯红、纯绿）实测输出：

```
全黑       det=1  decoded='7'  conf=0.995798  bbox=(319, 0, 1, 64)
全白       det=1  decoded='7'  conf=0.998516  bbox=(319, 0, 1, 64)
均匀灰     det=1  decoded='7'  conf=0.997114  bbox=(319, 0, 1, 64)
均匀噪点   det=1  decoded='7'  conf=0.998359  bbox=(319, 0, 1, 64)
水平条纹   det=1  decoded='7'  conf=0.996407  bbox=(319, 0, 1, 64)
垂直条纹   det=1  decoded='7'  conf=0.996349  bbox=(319, 0, 1, 64)
棋盘       det=1  decoded='7'  conf=0.998746  bbox=(319, 0, 1, 64)
纯红       det=1  decoded='7'  conf=0.997326  bbox=(319, 0, 1, 64)
纯绿       det=1  decoded='7'  conf=0.996319  bbox=(319, 0, 1, 64)
```

**解码文本恒为 `'7'`，置信度恒 ≈0.996–0.999。** 渲染文本（空串 / "0" / "1" / "7" /
"8" / "12" / "12345" / "1234567890" / "88888"）同样全部输出 `'7'`，置信度恒 0.9958。
更大规模验证：500 个随机输入、5 种数值尺度下，argmax 只出现过类别 `{0, 8}`（共 11 类可用）。

**3. 结论。**
- 该模型**不能**用于怪物检测，也**不能**用于 OCR（对真实文字无响应）。
- 它更像一个未训练完成 / 权重损坏的导出产物，分类头被单一类别支配。
- `data/legacy/` 中除该模型外，只有 `monster_data.yaml`（怪物数据）与
  `王冠之地-新.json`（地图路线），**没有任何 bbox 标注或检测模型**。

**因此：阶段 3 的「perception 模型探针」已按要求如实完成并记录，
但「用该模型做怪物检测」在事实上不可行，需要 A 提供真正的检测模型或说明该模型的用途。**

---

## 公开接口

```python
from perception import (
    # 主力：模板匹配
    TemplateMatcher, Template,   # NCC 匹配；match(frame, template) → list[Detection]
    load_templates,              # 递归加载目录下全部模板（名字用 "怪物名/动作名" 限定）
    TEMPLATE_SUFFIXES,           # 候选扩展名（真实格式按文件内容判定）
    DETECTION_SOURCE_TEMPLATE,

    # 图像解码（不依赖 PIL / opencv）
    load_image, decode_bmp, decode_png, to_gray,
    BMP_MAGIC, PNG_MAGIC, ImageIoError,

    # 融合与统一结构
    BoundingBox, Detection,      # Detection{bbox, label, confidence, source}
    Fusion, FusionConfig, FusionStats, iou,
    DEFAULT_MIN_CONFIDENCE, DEFAULT_IOU_THRESHOLD, DETECTION_SOURCE_FUSION,

    # ONNX（detect() 的 bbox 映射已废弃，见上）
    OnnxDetector, ModelInfo, DEPRECATED_BBOX_MAPPING,
    OnnxModelError, DETECTION_SOURCE_ONNX,
    MODEL_INPUT_HEIGHT, MODEL_WIDTH_STRIDE, CTC_BLANK_INDEX,
    resize_nearest,
    TemplateMatchError, FusionError,

    # 小地图 + 角色标记（只输出小地图内相对像素，不做 world 换算）
    SelfLocator, SelfPosition, MinimapRoi,
    MinimapFrameLocator, SelfMarkerDetector,
    SelfLocatorError, MinimapFrameNotFound, SelfMarkerNotFound,
    SOURCE_MINIMAP_FRAME, SOURCE_MINIMAP_LINES, SOURCE_MINIMAP_PANEL,
    SOURCE_MINIMAP_TEMPLATE, SOURCE_SELF_MARKER, SOURCE_MINIMAP_WHITE,

    # 分层流水线（第一层白框 + 第二层质心）
    MinimapPipeline, MinimapLock, MarkerFix, WhiteFrameCandidate,
    MARKER_HUE_RANGES, find_white_frame, find_marker_centroid,
)

# 第三层（坐标换算）在 spatial，编排在 loop——perception 不得 import 它们：
#   from spatial.coordinate_stage import CoordinateStage
#   from loop.layered_locator import LayeredSelfLocator
```

### 用法：真实模板 → Mock 帧 → Detection

```python
from capture.provider import Frame
from perception import Template, TemplateMatcher, load_image
import numpy as np

# 模板名用 "怪物名/动作名" 限定，避免 398 个目录里的同名文件互相覆盖
relative = "Orange Mushroom/stand"
template = Template.from_file(f"data/legacy/monster_templates/{relative}.png", name=relative)
image = load_image(f"data/legacy/monster_templates/{relative}.png")
width, height = template.size

canvas = np.full((90 + height + 20, 150 + width + 20, 3), 40, dtype=np.uint8)  # Mock 帧
canvas[90:90 + height, 150:150 + width] = image                               # 把模板贴进去

frame = Frame(data=canvas, source="mock", captured_at=0.0)
detections = TemplateMatcher(min_confidence=0.99).match(frame, template)
# → [Detection(bbox=BoundingBox(150, 90, w, h), label='Orange Mushroom/stand',
#             confidence≈1.0, source='template')]
```

批量加载（递归 + 名字限定 + 可限量）：

```python
from perception import load_templates

templates = load_templates("data/legacy/monster_templates", names=("Slime/stand", "Snail/hit"))
all_templates = load_templates("data/legacy/monster_templates", limit=50)  # 全量 3354 个约 69 s
```

## 小地图与角色定位（`self_locator.py`）

阶段 4 新增。目标客户端锁定 目标客户端，A（ChronoHelper v1.0.4）用三个写死的 BGR 灰度值
（154/171/238）配容差 14 去「猜」小地图外框颜色，换客户端版本或换画质就失效。
本模块改为**结构 + 无量纲相对量**判定，全程没有任何绝对 BGR 常量。

### 分层架构（用户要求：解耦，单点故障不崩溃）

原来的实现把「锁定小地图」「找角色标记」混在一条链上，任何一环出问题都会让整条
链路崩溃，而且失败原因难以定位（实战表现为"按了 left、角色也动了，但坐标卡死"）。
现在拆成**三层**，每层独立可测、独立可降级：

| 层 | 职责 | 归属 | 输出 | 失败表现 |
| --- | --- | --- | --- | --- |
| 第一层 | 锁定小地图 UI 窗口 BBox | `perception` | `MinimapLock`（window + content） | `MinimapFrameNotFound` |
| 第二层 | 角色标记质心 `(px, py)` | `perception` | `MarkerFix` | `SelfMarkerNotFound` |
| 第三层 | 像素 → 世界坐标（**保留**） | `spatial` | `Coordinate(system="map")` | `NotCalibratedError` |
| 编排 | 把三层串起来 | `loop/layered_locator.py` | `Coordinate` | 按层冒泡 |

为什么第三层不在本包：架构硬约束禁止 `perception` import `spatial`
（`tests/test_stage3_constraints.py::test_perception_does_not_import_decision_layers`
与 `tests/test_self_locator.py` 双重静态校验）。因此本包**只输出像素**，
坐标换算在 `spatial/coordinate_stage.py`，编排在 `loop/layered_locator.py`。

入口：

- `find_white_frame(bgr)` → `WhiteFrameCandidate | None`：第一层单函数入口；
- `find_marker_centroid(patch)` → `(px, py, area, bbox) | None`：第二层单函数入口；
- `MinimapPipeline`：第一 + 第二层的编排（`lock` / `find_marker` / `locate`）；
- `LayeredSelfLocator`（在 `loop`）：三层全跑，`locate_marker` 只到第二层，
  `locate` 走完第三层。

### 职责

- 在整帧中定位**小地图**（`MinimapRoi`：`left/top/width/height` + `confidence` + `source`）；
- 在小地图内定位**角色标记**（真实黄色=角色优先、真实青色=传送门兜底），输出小地图内相对像素；
- 只做感知，不做任何决策，不触发任何输入。

### 输入

- `capture.Frame`：uint8、`(H, W, 3)` 的 **RGB** 帧（`Frame.data` 按通道直接送 OpenCV；色相转换必须用 `COLOR_RGB2HSV`）；
- 可选注入的外框模板 `perception.template.Template`（调用方已有外框截图时走模板匹配分支）；
- 可选注入的 `TemplateMatcher` 与各项阈值（全部有默认值，可替换用于 A/B 实测）。

### 输出

- `MinimapRoi`：小地图在整帧中的位置（像素，原点整帧左上角）。
  `source` ∈ {`minimap_white_frame`（**白色 UI 边框，实测首选**）、
  `minimap_panel_dark`（暗色内容区先验，兜底）、
  `minimap_frame_gradient`（多尺度梯度环模板匹配，已降级）、
  `minimap_frame_lines`（`HoughLinesP` 直线组装矩形）、`minimap_frame_template`（注入模板）}。
- `MinimapLock`（分层后新增）：`window`（UI 窗口 BBox）+ `content`（深色地图内容区 BBox，
  由 window 按**外框比例**切割，支持小地图缩放）+ `candidate` + `reused_previous`。
  **第三层换算必须用 `content`**——比例尺只对地图内容区有意义，把标题栏高度算进去会整体偏移。
- `MarkerFix`（分层后新增）：`px` / `py`（内容区内质心）、`area`、`bbox`、
  `confidence`、`source`（`marker_solid` = 实心度直接决定 / `marker_solid_hue` = 实心度打平后色相决定）、
  `content`；`as_map_input()` 交给第三层。
- `SelfPosition`：`minimap_x` / `minimap_y`（**小地图内相对像素**）、`minimap`（所在 ROI）、
  `confidence`、`source`（固定 `hsv_yellow`）、`dot_area`、`dot_bbox`。
  - `frame_point()` → 整帧像素（相对坐标 + 小地图偏移），仅用于日志/调试；
  - `as_map_input()` → `(minimap_x, minimap_y)`，即交给 spatial 换算层的输入。
- 失败时抛 `SelfLocatorError` 的子类 `MinimapFrameNotFound` / `SelfMarkerNotFound`，
  绝不返回猜测坐标。默认 `DEFAULT_MIN_CONFIDENCE = 0.5`，低于阈值一律视为失败。
- `SelfLocator.diagnose_minimap(frame)` → `LocatorDiagnosis`：**只读诊断入口**，不抛异常，
  保留全部候选（含被淘汰的）及其指标与淘汰原因。定位行为与 `locate` 完全一致
  （后者内部就是调它），仅供 `scripts/run_closed_loop_probe.py --debug-locator` 使用。

### 禁止事项

- **不做 world 换算**：本模块只输出小地图内相对像素，`minimap -> world` 由
  `spatial.minimap_map.MinimapToWorldMapper` 负责（未标定时它显式拒绝换算）。
- **不 import** `spatial` / `decision` / `loop` / `input` / `safety`（禁止 3），
  由 `tests/test_stage3_constraints.py::test_perception_does_not_import_decision_layers`
  与 `tests/test_self_locator.py` 双重静态校验。
- **不做决策、不触发输入**：低置信结果必须由上层丢弃，不得直接驱动键鼠（硬约束 5）。
- 不引入写死的绝对 BGR 常量；A 的棕黄掩码（`90<=r,g<=175`、`18<=b<=60`、`45<=r-b<=130`）
  只作为**逆向得到的既有事实**复用，用于排除地图底色。

### 判定原理（为什么换画质不失效）

1. 帧转灰度后取梯度幅值（颜色无关），按 99.5 分位归一化；
2. `cv2.matchTemplate` + `TM_CCORR_NORMED` 在多尺度上匹配**空心方环**模板
   （只覆盖边框、内部全 0），因此不关心内部内容，也不关心外框灰度值；
3. 另一路用 `cv2.HoughLinesP` 的长直线聚类成矩形并检查对边覆盖度，
   补足模板匹配在「尺度取错」时的鲁棒性；
4. 每个候选都过三条**无量纲**判据：四条边梯度能量（取最小）/ 内部梯度能量 ≥ 1.8、
   外圈均匀度 ≥ 0.62、边框与内部灰度差 ≥ 0.12，外加长宽比 ≤ 1.8 与尺寸占比约束；
5. 角色标记在 HSV 空间判定（**真实颜色为黄色**：H ∈ [8,36]、S ≥ 150、V 用 Otsu 自适应抬升到 ≥ 180；`Frame` 是 RGB，用 `COLOR_RGB2HSV`），
   再用棕黄掩码膨胀后排除地图底色；分层链路的第二层额外要求**实心度 ≥ 0.8**
   （Solidity = 前景像素 / 凸包像素），按连通域**质心**（不是外接框中心）给出相对坐标，
   并要求连通域像素数 ≥ `DEFAULT_MIN_MARKER_AREA`（默认 **12**），避免把地上的小色斑当成角色；
6. 最后过**空间连续性过滤**（见下节），拒绝"没有证据的瞬移"。

### 第一层：白色 UI 边框锁定（实战首选，取代梯度检测）

用户明确要求：**废弃不稳定的梯度检测，改用更可靠的白色边框/轮廓检测**，在屏幕
左上象限锁定小地图的准确边界（BBox）。实测证实这个决定是对的。

实测的小地图真实结构（`.tmp/minimap_zoom.png`，4x 放大）：一个**纯白圆角窗口**，
含 `MINI MAP` 标题栏、`−`/`+` 按钮、蓝色 `WORLD` 按钮，深色地图内容区在内部。

| 测量项 | 实测值 |
| --- | --- |
| 边框像素 | **纯白**：`S=0`、`V=255`（不是米白） |
| 边框外侧紧邻像素 | `V=0`（对比度是整帧最强的结构性特征） |
| UI 窗口 BBox | `(12,35) 134x126`（含标题栏与按钮） |
| **内容区外框 BBox** | **`(12,62) 134x87`**（四边白占比 0.985~1.000） |
| 深色地图内容区 | `(17,63) 124x85`（相对外框：左 +5 / 上 +1 / 右 5 / 下 1） |
| 8 帧一致性 | 长白行 `[35,39,52,62,148,160]`、长白列 `[12,14,15,16,141,142,143,145]` **逐字节相同** |

算法（全部无量纲，无绝对 BGR 常量）：

1. 只在**左上象限**（前 1/2 宽高）搜索——小地图固定在左上，实测中心 `(79,106)`；
2. 纯白掩码：`V >= 245` 且 `S <= 30`；
3. 找"长白横线"与"长白竖线"：整行/整列的**最长连续白 run** 达到长度门槛（80 / 60）；
4. 相邻白线合并成一条边（双层边框会给出相邻两三条线，实测间隔 ≤ 4）；
5. 枚举 上/下 × 左/右 的边组合，逐条校验：四边白像素占比 ≥ 0.90、框内深色占比 ≥ 0.35、
   边长 40~600、长宽比 ≤ 1.8；
6. 按 `edge_fraction * min(1, dark/0.5)` 打分取最优。

**内容区按比例切割（支持小地图缩放）**：白框 -> 内容区不再依赖"固定 +5/+1"，也
不再依赖"暗色连通域"，而是按外框尺寸比例换算：左右各 `5/134`、上下各 `1/87`。
因此 canonical `134x87 -> (17,63)124x85`（**逐像素零变化**），
放大后的 `260x168 -> (22,37)240x164`（长宽比 1.463，≈真实 1.459）。
旧实现用暗色连通域：小地图一旦放大，地图上半部分变亮（V>90），暗掩码只覆盖下半条带，
最大暗连通域变成 `250x95`（长宽比 2.63，纵向丢约 40%）——这正是 A 类失败帧的根因。

**为什么梯度检测必须降级 / 兜底默认关闭**：实测 8/8 帧里，梯度环匹配把 124x85 的小地图
报成盖在静态雪白地形上的 `(0,156) 203x203`——它匹配到的是主视图地形，不是小地图。
更严重的是登录界面等"根本没有小地图"的画面，梯度候选会抢答出 `321x321/518x518/282x282`
的地形方块，下游会在错误区域找标记。因此 `MinimapPipeline` 的 `fallback_to_structure`
**默认 False**：白框失败直接抛 `MinimapFrameNotFound`，由上层重试/停止。

**"上一帧校验"而不是"随便找一个框"**（用户明确要求）：本帧第一层失败时，
用**上一帧成功锁定的**框在**当前帧**上重新校验（四边白占比 + 内部深色占比仍达标）
才采纳，并标记 `reused_previous=True`；否则如实抛 `MinimapFrameNotFound`。

### 第二层：实心度主判据 + 色相辅助

**通道契约**：`Frame` 是 **RGB**（capture/provider.py:20,74；capture/windows.py:383-385
把 GDI 的 BGRA 转成 RGB），因此本模块色相转换统一用 `COLOR_RGB2HSV`
（`_rgb_to_hsv`）。历史实现误用 `COLOR_BGR2HSV`，色相呈 `(120-H) mod 180` 镜像，
把真实黄色的角色叫成"青色"、真实青色的传送门叫成"黄色"——语义整体反转，
但掩码仍侥幸选中同一块像素，所以一直没被发现。

实测**真实颜色**：角色是**黄色实心块**（`RGB≈(238,234,4)`、`H_true≈29.4`、
`S≈250`、`V≈238`、面积 20、外接框 6x6、质心 `(19.50, 28.50)`）；
传送门是**青色空心环**（`RGB≈(54,180,221)`、`H_true≈97`、`area=36`，更大）。

`MARKER_HUE_RANGES`（真实颜色语义，黄色=角色第一优先级）：

| 色相 | 区间（RGB2HSV） | S 下限 | V 下限 | 说明 |
| --- | --- | --- | --- | --- |
| 黄色 | `H∈[8,36]` | 150 | 180 | **角色（第一优先级）** |
| 青色 | `H∈[80,102]` | 80 | 120 | 传送门（兜底） |

> 端点说明：`[8,36]` 与 `[80,102]` 分别是旧 BGR 语义 `[84,112]` / `[18,40]` 在
> R/B 互换下的精确镜像，因此修复前后掩码逐像素等价（已在 8 个真实客户端录帧上验证）。
> 真实标记 H 距区间端点 ≥ 5 个单位，不受 uint8 端点量化影响。

**判定顺序（本轮升级：实心度升为主判据）**：

1. **实心度过滤**：每个色相通道的每个连通域计算
   `Solidity = foreground_pixels / convex_hull_pixels`（口径 1），
   `< min_solidity`（默认 **0.8**）直接剔除 —— 空心环（传送门）出局；
2. **色相优先级**：只剩实心候选后，真实黄色（角色）> 真实青色（传送门）；
3. **同色相内平局**：按 `score = area / aspect` 取最大（面积更大、更方正者优先）。
   跨色相通道**绝不按面积比较**（传送门 area=36 > 角色 20，按面积会选错）。

**为什么不能只靠色相（S2 反例）**：把角色与传送门的颜色对调后，
"黄色=角色"的优先级会把**黄色空心环**当成角色（上一轮实测确实错选到 (79.96,60)）。
实心度与颜色无关，S2 下正确选中**青色实心块** (30.0,20.0)。色相现在只负责
"实心候选之间的平局"（S3：黄+青都实心 → 选黄色）。

**全空心（S4）**：两个环都被实心度剔除 → `find_marker_centroid` 返回 `None`，
`MinimapPipeline.find_marker` 抛 `SelfMarkerNotFound`，绝不误选。

**来源命名（source）**：
- `marker_solid`：只有单一色相通道留下实心候选（实心度直接决定）；
- `marker_solid_hue`：多个色相通道都有实心候选，由色相优先级打破平局（色相辅助）；
- 遗留的 `SelfLocator`（`SelfMarkerDetector` 单通道）仍报告 `hsv_yellow`，本轮未接线 runner。

用**质心**（`cv2.connectedComponentsWithStats` 的 `centroids`）而不是外接框中心：
标记可能被边缘裁切或形状不规则，外接框中心会被拉偏。

面积下限 `DEFAULT_MIN_MARKER_AREA = 12` 排除地上小色斑——实测旧实现会把
`area=18, 9x4` 的米色地形斑当成角色，置信度只有 0.561。

### 第一层 + 第二层实测稳定性（真实客户端，12 帧连续采样）

| 输出 | 12 帧唯一值数 | 值 |
| --- | --- | --- |
| 层1 窗口 BBox | **1** | `(12,62) 134x87` |
| 层1 内容区 BBox | **1** | `(17,63) 124x85` |
| 层2 质心 `(px, py)` | **1** | `(19.50, 28.50)` |
| 层3 世界坐标 | **1** | `(-688, -633)` |

即 12 帧全部逐字节一致，完全稳定。

### 暗色内容区直检（保留：作为第一层失败后的兜底）

**实战现象**：连续 8 帧真实画面，梯度/直线候选一致地把小地图报成
`(0,156,203x203)`——一个盖在主视图静态地形上的框，真实小地图在
`(17,63,124x85)`。框错则角色标记必然落在框外，定位恒失败，闭环表现为
"按了键但坐标不动"。

**根因**：小地图内容区是**暗色面板**（实测 S ≤ 60、40 ≤ V ≤ 90），而梯度候选
只看"边缘能量"，主视图里大片地形边缘比小地图边框更强，于是被抢先选中。

**做法**（`_find_dark_panel`，在梯度候选之前先跑）：

1. 掩码 `(S <= 60) & (40 <= V <= 90)`，取连通域；
2. 过滤：面积 ≥ 帧面积 × 0.002、填充率 ≥ 0.25、长宽比 ≤ 1.8；
3. **交叉确认**：面板内部必须有 ≥ 2 个高饱和像素团（S ≥ 100 且 V ≥ 100）——
   即角色标记 + 传送门/NPC。这一步把"真小地图"和"主视图里的暗色地形"分开；
4. 命中则直接返回，`source = minimap_panel_dark`，跳过梯度与直线候选。

实测：8/8 帧稳定命中 `(17,63,124x85)`，`confidence ≈ 0.799`。
判据全部是**无量纲相对量**，没有任何绝对 BGR 常量。

> **适用范围澄清（本轮更新）**：该"暗色内容区直检"属于 `SelfLocator`（遗留生产链路）
> 与**显式开启**的结构兜底；`MinimapPipeline` 的 `fallback_to_structure` **默认 False**，
> 白框失败时直接抛 `MinimapFrameNotFound`，不再让梯度/面板候选抢答。若显式开启，
> 结果还必须通过 `_structure_fallback_plausible` 合理性校验（深色占比 0.35~0.95、
> 高饱和像素占比 ≤ 10%）；登录界面等高饱和画面（实测 17%~33%）会被拒绝。

### 空间连续性过滤（Spatial Continuity Filter，实战修复）

**实战现象**：站在绳索/平地上时，小地图坐标在 `(836,-728)` 与 `(690,-675)` 之间
疯狂横跳，跨度 140+ px，最后变成 `null`。根因是小地图上**不止一个高饱和元素**
（传送门环、NPC 高亮都可能命中掩码），逐帧独立取"最大连通块"会在两个
候选之间来回选中不同的那个，再叠加坐标换算就表现为"角色瞬移"。

过滤规则（`SelfMarkerDetector._apply_continuity_filter`）：

| 情形 | 行为 |
| --- | --- |
| 首帧（无历史） | 无条件接受 |
| 帧间位移 ≤ `max_jump_px`（默认 **30px**） | 接受 |
| 位移 > 30px，且置信度提升 ≥ `confidence_gain`（默认 **0.12**） | 接受（真实的快速移动 / 换了更清晰的目标） |
| 位移 > 30px，置信度提升不足 | **抛 `SelfMarkerNotFound`** |

**为什么抛错而不是"沿用上一帧坐标"**：沿用等于用旧数据伪装新观测，会让闭环的
"按键后重新定位验证"失效——永远看到"没动"，进而误判卡住。上层拿到失败就会
安全停下，比带着噪声鬼畜安全得多。

**被拒绝的帧绝不写入历史**，否则下一帧会以噪声为基准继续漂。

**已知取舍**：每步 < 30px 的**缓慢漂移**不会被拦住（连续 5 次 × 25px = 125px 会
被放行）。这是有意的——过紧会误杀真实移动（角色单帧确实能走 20+px），而实战
横跳是 140px 的**单帧跳变**，30px 阈值已能干净拦住。见
`tests/test_continuity_filter.py::test_known_limitation_slow_drift_is_not_blocked`。

`reset_tracking()` 用于换地图/重新标定后清空历史，否则新地图首帧会被误拒。

### 外框误判回退（`SelfLocator._retry_with_last_minimap`）

**实测另一个独立成因**：连续采 8 帧真实画面，有 3 帧把小地图外框报成
`203x203`（真实内容区是 `124x85`），角色标记落在误判框外，标记检测器报
"没有满足面积/长宽比约束的角色标记连通块"——同样表现为**间歇性定位为 `null`**。
这跟标记横跳是两个不同的问题，只修连续性过滤救不了它。
（注：该问题现已由上面的**暗色内容区直检**从源头解决，回退逻辑保留作为兜底。）

回退规则：新外框里找不到黄点时，用**上一次成功定位的外框**重试一次；
只有旧框里能找到才采纳旧框。这个判据正好区分两种情况：

| 情形 | 新框 | 旧框 | 结论 |
| --- | --- | --- | --- |
| 外框误判 | 找不到 | 找得到 | 采纳旧框，继续跑 |
| 角色真的丢失 | 找不到 | 找不到 | 如实报错，安全停下 |

修复后实测连续 15 帧全部成功（外框稳定 518x518），不再间歇性 `null`。

### 容错度（真实客户端实测后加的）

合成帧上四条边都干干净净，判据可以卡死；**真实客户端上不是这样**。实测在真实游戏里
跑 `--dry-run` 时出现过「候选数 36，全部被否决」——底层检测器找到了 36 个矩形，
但严格的五路 AND 把它们全毙了。原因有两类：

- **任务框/血条/聊天框压住小地图的一条边**：`min(四条边)` 直接掉到 0；
- **小地图内部有建筑、道路、文字**：污染外圈采样，均匀度与灰度差被拉低。

于是判据分两层，**先严后宽**：

| 层次 | 判据 | 用途 |
| --- | --- | --- |
| 严格（`_metrics_pass_strict`） | 四条边齐全 + 全部原始阈值 | 最高标准，排序优先 |
| 容错（`_metrics_pass`） | 允许 **1** 条边失效，用「第三条最强边」判 | 遮挡场景的退路 |

容错有三条硬边界，不是无原则放宽：

1. **门槛卡在「第三条最强边」上，不是三条边的均值**。用均值会放过
   `0/0/0/212` 这种只有一条边的假矩形（212/3 = 70 远超门槛 18）。
   要求第三条边本身够硬，才等价于「至少三条边真实存在」。
2. **单边门槛不打折**（`OCCLUDED_RING_ENERGY_FACTOR = 1.0`）。容错的含义是
   「少要求一条边」，不是「把每条边的要求降低」——试过 0.75，
   结果 `20/520/51/520` 这种「两条真边 + 两条杂边」的假矩形也能过线。
3. **绝对能量判据不参与放宽**。放宽的是「形状是否漂亮」，不是「这里到底有没有线」。

另外新增 `side_balance`（最弱边 / 最强边 ≥ 0.5）：真边框四条边同源、强度天然接近，
而「遮挡块下沿冒充边框」时强度只有真边的 10%~40%。这个量能识破后者，
避免它骗过 `min()` 门槛后把 ROI 整体拉偏（**静默的坐标误差比直接失败更危险**）。

识别出「有一条边是假的」后，会尝试 **补边修复**：小地图接近正方形，知道三条边就能
推出第四条（`_complete_weak_edge`）。修复结果必须满足「另外三条边依然坚硬且同源」
才被采信，否则放弃。排序优先级是 **严格通过 > 补边修复 > 纯容错**。

### 用法

```python
from capture.provider import Frame
from perception import SelfLocator, SelfLocatorError

locator = SelfLocator(min_confidence=0.5)   # 默认即是 0.5
frame = Frame(data=bgr_ndarray, source="mock", captured_at=0.0)
try:
    position = locator.locate(frame)
except SelfLocatorError:
    ...                                     # 低置信 / 找不到：绝不猜坐标
else:
    minimap_x, minimap_y = position.as_map_input()   # 小地图内相对像素
```

---

## 依赖声明

`pyproject.toml` 中已新增（用户已预先授权，理由见上）：

- `onnxruntime>=1.20,<2.0` —— 运行时推理。
- `numpy>=1.26,<3.0` —— 张量运算与 FFT（`np.fft`）。
- 可选 extra `probe = ["onnx>=1.14"]` —— 仅用于读取图结构计算置信度；缺失不影响推理。

**未新增**任何图像库：`image_io.py` 只用标准库 `struct` + `zlib` + `numpy`
解析 BMP 与 PNG，模板匹配只用 `numpy` 的积分图与 FFT。**PIL 未引入**，
由 `tests/test_stage3_constraints.py::test_no_undeclared_third_party_runtime_imports` 静态校验。
（PIL 仅在本机 `.tmp` 探针脚本里用于交叉验证解码器，不在项目代码、不在依赖声明中。）

OpenCV 则**已经引入**（`opencv-python-headless>=4.8,<6.0`，见 `pyproject.toml` 与上文依赖声明）：
`perception/self_locator.py` 用 `cv2.matchTemplate` 做多尺度梯度环模板匹配、
`cv2.HoughLinesP` 做直线段组装、`cv2.cvtColor` 做 HSV 转换。它是**声明过的运行时依赖**，
由同一个静态测试通过 `IMPORT_ALIASES = {"cv2": "opencv-python-headless"}` 校验别名。
`image_io.py` / `template.py` 的解码与匹配路径仍然**不依赖 OpenCV**。

### 为什么需要 `image_io.py`

模板库的扩展名统一是 `.png`，但**内容格式是混的**：实测 3355 个文件里
2553 个是真 PNG（`89 50 4e 47`）、801 个是 24 位无压缩 BMP（`42 4d`）。
按扩展名当 PNG 解码必然失败，因此解码按**文件内容魔数**判定格式，不信任扩展名。

两个解码器都只用标准库（`struct` + `zlib`）加 `numpy`，**不引入 PIL / OpenCV**：

- `decode_bmp`：24 位无压缩、处理 stride 填充与 bottom-up 行序；
- `decode_png`：8 位 RGB/RGBA、非隔行，实现行过滤器 0–4（None/Sub/Up/Average/Paeth）。
  RGBA 的 alpha 直接丢弃而**不做背景合成**——实测模板不存在全透明像素
  （全局最小 alpha = 17），合成会凭空造出背景色，属于造假数据。

**交叉验证结果（与 PIL 逐字节比对，`maxdiff = 0`）：**

| 格式 | 样本数 | 差异数 |
| --- | --- | --- |
| PNG | **2553 / 2553** | **0** |
| BMP | **801 / 801** | **0** |

即：解码器输出与 PIL 完全一致，覆盖了模板库里的**每一个**文件。
唯一例外是 `Angry Frankenroid/attack1_1.png`（0 字节，PIL 也无法识别），
`load_templates` 会记录 WARNING 并跳过它，不让单个坏文件拖垮整个模板库。
