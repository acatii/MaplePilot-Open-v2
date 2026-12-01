"""perception/self_locator.py：鲁棒视觉定位——先找小地图，再找角色标记（真实颜色为黄）。

为什么不再用硬编码 BGR 阈值
==========================
A（ChronoHelper v1.0.4）用三个写死的 BGR 灰度值列表（154/171/238）配合容差 14
去「猜」外框颜色：换一个客户端版本、换一次画质或伽马设置，整条链路就失效。
本模块改为**结构 + 相对量**判定，全程没有任何绝对 BGR 常量：

1. 帧转灰度后取梯度幅值（颜色无关），按 99.5 分位归一化；
2. **OpenCV 模板匹配**（`cv2.matchTemplate` + `TM_CCORR_NORMED`）在梯度图上做**多尺度**
   「空心方环」模板搜索：外框是帧内唯一的强闭合矩形边缘，环模板只覆盖边框、内部全 0，
   因此既不关心内部内容，也不关心外框到底是 150 灰还是 238 灰；
3. 另一路候选来自 `cv2.HoughLinesP` 的**长直线**——把水平/垂直线聚类成
   矩形并检查对边覆盖度。这一路补足模板匹配在「尺度取错」时的鲁棒性；
4. 每个候选都用**无量纲相对量**打分：四条边的梯度能量与内部梯度能量之比、
   外圈均匀度（边框是不是一条均匀色带）、边框与内部灰度差、尺寸占比。
   三个判据都是比值，换客户端/换画质不失效。

若调用方手里已有一张外框截图，也可以注入 `Template`，此时走既有模板匹配
（`perception.template.TemplateMatcher`），同样不引入颜色常量。

角色标记：HSV 亮黄（真实颜色）+ A 逆向得到的「棕黄掩码」排除背景
============================================================
**通道契约（重要）**：`capture` 的 `Frame` 是 **RGB**（capture/provider.py:20,74；
capture/windows.py:383-385 把 GDI 的 BGRA 转成 RGB）。因此本模块的色相转换统一用
`COLOR_RGB2HSV`。历史上误用 `COLOR_BGR2HSV`，色相呈 `(120-H) mod 180` 镜像，
把"黄色实心=角色、青色空心=传送门"整体说反（掩码仍侥幸选中同一块像素）。
A 的棕黄掩码（`90<=r,g<=175`、`18<=b<=60`、`45<=(r-b)<=130`）是它用来剔除
地图底色的，实测有效，故**复用**；亮黄判定放在 HSV 空间（H 落在黄色区间、S/V 双高），
V 通道再用 Otsu 自适应抬高阈值（亮度阈值随帧自适应，不是写死的数字）。
这里保留的数值阈值是**逆向得到的既有事实**与**可注入默认值**，不是本模块新造的颜色常量。

边界（硬约束 5 / 禁止 3）
======================
本模块只输出**小地图内相对像素**与 confidence/source，不做任何决策，也不 import
spatial/decision/loop/input/safety。换算成 world 坐标由
`spatial.minimap_map.MinimapToWorldMapper` 负责（用户尚未提供真实坐标系，
未标定时该 mapper 会显式拒绝换算，绝不猜测）。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from capture.provider import CaptureRoiError, Frame, Roi
from perception.template import Template, TemplateMatcher, TemplateMatchError

LOGGER = logging.getLogger(__name__)

#: 外框来源：多尺度梯度环模板匹配（OpenCV matchTemplate，无颜色常量）。
SOURCE_MINIMAP_FRAME: Final[str] = "minimap_frame_gradient"
#: 外框来源：直线段组装的矩形（OpenCV HoughLinesP）。
SOURCE_MINIMAP_LINES: Final[str] = "minimap_frame_lines"
#: 外框来源：调用方注入的外框模板。
SOURCE_MINIMAP_TEMPLATE: Final[str] = "minimap_frame_template"
#: 外框来源：小地图 UI 窗口的**白色边框**（实测最稳的一层，首选）。
SOURCE_MINIMAP_WHITE: Final[str] = "minimap_white_frame"
#: 外框来源：小地图面板的暗色内容区（HSV 低饱和 + 中低亮度连通域）。
SOURCE_MINIMAP_PANEL: Final[str] = "minimap_panel_dark"
#: 手动框选的小地图窗口。**来源必须如实标注**——它不是视觉识别的结果，
#: 而是用户提供的先验。下游若要区分"自动检测"与"人工指定"，靠这个值。
SOURCE_MINIMAP_MANUAL: Final[str] = "minimap_manual_box"
#: 角色标记来源（遗留 SelfMarkerDetector 链路）：HSV 亮黄（真实颜色）。
#: 旧值 "hsv_cyan" 是 BGR/RGB 通道混淆时代的错误命名。
SOURCE_SELF_MARKER: Final[str] = "hsv_yellow"
#: 第二层来源：**实心度直接决定**（只有单一色相通道留下实心候选）。
SOURCE_SELF_MARKER_SOLID: Final[str] = "marker_solid"
#: 第二层来源：实心度打平后由**色相优先级**决定（多个色相通道都有实心候选）。
SOURCE_SELF_MARKER_HUE: Final[str] = "marker_solid_hue"

#: 默认最低置信度：低于它一律视为定位失败（低置信绝不触发输入）。
DEFAULT_MIN_CONFIDENCE: Final[float] = 0.5
#: 空间连续性过滤：允许的帧间最大位移（像素）。
#: 小地图上角色标记直径约 10px、单帧真实位移远小于此值；
#: 实测误认时跨度 140+px，30px 能干净地把两者分开。
DEFAULT_MAX_JUMP_PX: Final[float] = 30.0
#: 空间连续性过滤：跳变放行所需的置信度增益。
#: 0.12 表示"本帧必须比上一帧可信明显更多"才允许认作真实移动。
DEFAULT_CONFIDENCE_GAIN: Final[float] = 0.12
#: 角色标记连通域的最小像素数：低于它视为地面小色斑，不是角色标记。
#: 实测真标记（黄色实心块）area=20~25（6x6 菱形），米色地形误认物 area=18 且形状扁平，
#: 因此面积下限只做粗筛，真正区分靠色相 + 长宽比。
DEFAULT_MIN_MARKER_AREA: Final[int] = 12
#: 实心度主判据阈值（口径 1：foreground_pixels / convex_hull_pixels）。
#: 实测：角色实心块 0.8333、传送门空心环 0.6923；0.8 是二者之间的实测分界。
#: 判定顺序是"先实心度、后色相"——实心度与颜色无关，颜色对调也不会选错。
DEFAULT_MIN_SOLIDITY: Final[float] = 0.8
#: 小地图边长下限（像素）。
DEFAULT_MIN_MINIMAP_SIDE: Final[int] = 40
#: 小地图边长占帧短边的上限比例。
DEFAULT_MAX_MINIMAP_RATIO: Final[float] = 0.72
#: 小地图边长占帧短边的下限比例（真实小地图都占屏幕相当一块）。
DEFAULT_MIN_MINIMAP_RATIO: Final[float] = 0.12
#: 环模板厚度相对边长的比例。
DEFAULT_RING_THICKNESS_RATIO: Final[float] = 0.035

#: 相对判据 1：四条边梯度能量（取最小值）/ 内部梯度能量 的下限（无量纲）。
MIN_RING_ENERGY_RATIO: Final[float] = 1.8
#: 绝对判据：四条边里最弱一条的原始梯度强度下限（Sobel 原始量，与分辨率无关）。
#: 纯噪声区域这一值约 10~20，真实边框在 200 以上；取 24 既能挡住"整块都很平"
#: 的假矩形，又给暗色/细边框留了足够余量。
MIN_RING_ENERGY: Final[float] = 24.0
#: 相对判据 2：外圈均匀度的下限（边框必须是一条均匀色带）。
MIN_BORDER_UNIFORMITY: Final[float] = 0.62
#: 相对判据 3：边框与内部平均灰度差 / 较大者 的下限（无量纲）。
MIN_BORDER_CONTRAST: Final[float] = 0.12
#: 外圈均匀度判定的灰度容差。
BORDER_UNIFORMITY_TOLERANCE: Final[int] = 10
#: 候选矩形长宽比上限（小地图不会太扁）。
MAX_ASPECT_RATIO: Final[float] = 1.8

# ---------------------------------------------------------------------------
# 容错度（真实客户端实测反馈：合成帧上严丝合缝的判据在真实 UI 上会全灭）
# ---------------------------------------------------------------------------
#: 允许被遮挡的边数。真实客户端里任务框、血条、聊天框会压住小地图的一条边，
#: 此时 min(四条边) 会掉到 0，但另外三条边依然很硬。允许 1 条边失效，
#: 用剩下三条（ring_energy_top3 / side_energy_ratio_top3）判定。
MAX_OCCLUDED_SIDES: Final[int] = 1
#: 遮挡容错时，剩下三条边的门槛相对主判据的系数。
#: 取 1.0 = **不打折**：容错的含义是"少要求一条边"，而不是"把每条边的要求降低"。
#: 早先试过 0.75，结果 20/520/51/520 这种"两条真边 + 两条杂边"的假矩形也能过线
#: （第三条边 51 ≥ 18），说明降低单边门槛会直接把误报放进来。
#: 真实小地图被挡住一条边时，另外三条仍是同一条真边框，强度不会打折。
OCCLUDED_RING_ENERGY_FACTOR: Final[float] = 1.0
#: 同上，能量比门槛的系数（同样不打折）。
OCCLUDED_RING_ENERGY_RATIO_FACTOR: Final[float] = 1.0
#: 均匀度 / 灰度差判据的容错余量：内部纹理（建筑、道路、文字）会污染外圈采样，
#: 真实边框往往拿不到合成帧那样的 0.9+。这两个余量只放宽"相对量"，
#: 绝对能量判据不参与放宽——否则等于取消一切门槛。
BORDER_UNIFORMITY_SLACK: Final[float] = 0.18
BORDER_CONTRAST_SLACK: Final[float] = 0.05
#: 四条边强度的均衡度下限：最弱边 / 最强边。
#: 真实小地图的四条边来自同一圈边框，强度天然接近（合成帧里是 1.0）；
#: 而"被遮挡块下沿冒充边框"时，那条假边的强度只有真边的 10%~20%。
#: 实测：遮挡场景下假边 83 vs 真边 520 = 0.16、"遮挡块下沿"200 vs 520 = 0.38，
#: 都低于此阈值；真边框四边同源，实测为 0.9~1.0。
MIN_SIDE_BALANCE: Final[float] = 0.5

#: 每个尺度保留的模板匹配峰个数。
TEMPLATE_PEAKS_PER_SCALE: Final[int] = 3

#: 直线候选：最小边长占帧短边比例。
LINE_MIN_SIDE_RATIO: Final[float] = 0.12
#: 直线候选：对边覆盖度下限。
LINE_MIN_COVERAGE: Final[float] = 0.6
#: 直线候选：水平/垂直线聚类的位置容差（像素）。
LINE_CLUSTER_TOLERANCE: Final[float] = 3.0

#: HSV 黄色区间（OpenCV 的 H 范围是 0-180）——**RGB2HSV 真实颜色语义**。
#: 角色标记是真实黄色实心块：实测 H_true≈29.4、S≈250、V≈238。
#: 端点 [8,36] 不是随手取的，而是旧 BGR 语义 [84,112] 在 R/B 互换下的**精确镜像**
#: （H_true = image([84,112]) = [8,36]），保证掩码逐像素等价、修复前后行为不变。
HUE_YELLOW_LO: Final[int] = 8
HUE_YELLOW_HI: Final[int] = 36
SAT_YELLOW_LO: Final[int] = 150
#: V 通道下限（Otsu 自适应阈值不会低于它，也不会被抬到荒唐的高度）。
VALUE_YELLOW_LO: Final[int] = 180
#: Otsu 自适应阈值的上限保护。
VALUE_YELLOW_CAP: Final[int] = 250

#: HSV 青色区间——**RGB2HSV 真实颜色语义**（传送门空心环，实测 H_true≈97）。
#: 端点 [80,102] 同理是旧 BGR 语义 [18,40] 的精确镜像，保证掩码等价。
#: 该区间不再作为角色标记的默认区间（角色是真实黄色，见 HUE_YELLOW_*）。
HUE_CYAN_LO: Final[int] = 80
HUE_CYAN_HI: Final[int] = 102
SAT_CYAN_LO: Final[int] = 80
VALUE_CYAN_LO: Final[int] = 120
#: Otsu 自适应阈值的上限保护。
VALUE_CYAN_CAP: Final[int] = 240

#: 小地图面板（暗色内容区）检测：HSV 低饱和 + 中低亮度。
#: 实测面板底色 BGR(74,62,62) -> S≈41、V≈74，整帧只有这一块满足条件。
PANEL_SAT_MAX: Final[int] = 60
PANEL_VALUE_LO: Final[int] = 40
PANEL_VALUE_HI: Final[int] = 90
#: 面板连通域的最小面积占比（相对整帧像素数）：太小是噪点，不是面板。
PANEL_MIN_AREA_RATIO: Final[float] = 0.002
#: 面板连通域的最小填充率（面积 / 外接框面积）：实测真面板 0.566。
PANEL_MIN_FILL: Final[float] = 0.25
#: 面板外接框的最大长宽比：真面板 1.46。
PANEL_MAX_ASPECT: Final[float] = 1.8
#: 面板内至少要找到的高饱和标记数（角色 + 传送门/NPC 图标），用于交叉确认。
PANEL_MIN_MARKERS: Final[int] = 2

# ---------------------------------------------------------------------------
# 第一层：白色 UI 边框（实测最稳，首选路径）
# ---------------------------------------------------------------------------
#: 白框像素阈值：实测边框是纯白 (S=0, V=255)，外侧紧邻像素 V=0，对比极强。
#: 角色黄点的标准边长范围（实测 4x4 ~ 7x7）。
#: 粘连切割时只在这些尺寸里滑窗——与 AI3 DEFAULT_YELLOW_CANDIDATE_SIZES 对应。
MIN_DOT_SIDE: Final[int] = 4
MAX_DOT_SIDE: Final[int] = 7

WHITE_MIN_VALUE: Final[int] = 245
#: 白框像素的最大饱和度：纯白/近白才算边框，避免把浅色地形算进来。
WHITE_MAX_SAT: Final[int] = 30
#: 只在前 1/2 宽高（左上象限）里找：小地图固定在左上角（实测中心 (79,106)）。
WHITE_SEARCH_RATIO: Final[float] = 0.5
#: 一条横线至少要连续这么多个白像素才算"边框线"（实测 124~134）。
WHITE_MIN_H_RUN: Final[int] = 80
#: 一条竖线至少要连续这么多个白像素（实测 85~126）。
WHITE_MIN_V_RUN: Final[int] = 60
#: 相邻白线合并成"一条边"的最大间隔（实测双层边框间隔 <= 4）。
WHITE_LINE_MERGE_GAP: Final[int] = 4
#: 四条边的最小白像素占比：实测 0.985~1.000，取 0.90 留足容差。
WHITE_MIN_EDGE_FRACTION: Final[float] = 0.90
#: 白框内部的最小深色占比：内容区必须真的是深色地图（实测 0.645）。
WHITE_MIN_DARK_FRACTION: Final[float] = 0.35
#: 白框内部判定"深色"的灰度上限。
WHITE_DARK_GRAY_MAX: Final[int] = 110
#: 白框允许的最小/最大边长（像素）：实测 134x87。
WHITE_MIN_SIDE: Final[int] = 40
WHITE_MAX_SIDE: Final[int] = 600
#: 白框允许的最大长宽比（实测 1.54）。
WHITE_MAX_ASPECT: Final[float] = 1.8

# ---------------------------------------------------------------------------
# 白框 -> 内容区：按比例切割（支持小地图缩放）
# ---------------------------------------------------------------------------
#: 比例基准来自 canonical 实测：窗口 134x87、内容区 124x85，
#: 即左右各留 5px（5/134）、上下各留 1px（1/87）。
#: 比例切割对缩放不变：134x87 -> 124x85（零变化）；260x168 -> 240x164（长宽比 1.463）。
CONTENT_PAD_RATIO_X: Final[float] = 5.0 / 134.0
CONTENT_PAD_RATIO_Y: Final[float] = 1.0 / 87.0

# ---------------------------------------------------------------------------
# 第二层：角色标记色相（真实颜色：黄色=角色，青色=传送门）
# ---------------------------------------------------------------------------
#: 角色标记色相区间表：(H_lo, H_hi, S_lo, V_lo, 权重) —— 全部是 **RGB2HSV 真实颜色语义**。
#: 第一优先级 = 真实**黄色**（角色实心块，实测 H_true≈29.4）；
#: 第二优先级 = 真实**青色**（传送门空心环，实测 H_true≈97）。
#: 两对端点分别是旧 BGR 语义下 [84,112] / [18,40] 的精确镜像，故掩码与修复前逐像素一致。
MARKER_HUE_RANGES: Final[tuple[tuple[int, int, int, int, float], ...]] = (
    (HUE_YELLOW_LO, HUE_YELLOW_HI, SAT_YELLOW_LO, VALUE_YELLOW_LO, 1.0),  # 黄色=角色（第一优先级）
    (HUE_CYAN_LO, HUE_CYAN_HI, SAT_CYAN_LO, VALUE_CYAN_LO, 0.9),          # 青色=传送门
)

#: A 逆向得到的棕黄掩码（BGR 通道区间，闭区间）。
BROWN_R_LO: Final[int] = 90
BROWN_R_HI: Final[int] = 175
BROWN_G_LO: Final[int] = 90
BROWN_G_HI: Final[int] = 175
BROWN_B_LO: Final[int] = 18
BROWN_B_HI: Final[int] = 60
BROWN_RB_LO: Final[int] = 45
BROWN_RB_HI: Final[int] = 130
#: 棕黄掩码膨胀核（把底色外扩一圈，避免吃掉贴着底色的黄点边缘）。
BROWN_DILATE_KERNEL: Final[int] = 3


class SelfLocatorError(RuntimeError):
    """定位失败：帧内没有可信的小地图或黄点。"""


class MinimapFrameNotFound(SelfLocatorError):
    """帧内找不到小地图外框。"""


class SelfMarkerNotFound(SelfLocatorError):
    """小地图内找不到黄点（角色标记）。"""


def _as_bgr_array(frame: Frame) -> np.ndarray:
    """取帧的 uint8 三通道数组，并做形状自检（通道顺序遵循 Frame 的 RGB 契约）。"""
    data = np.asarray(frame.data)
    if data.ndim != 3 or data.shape[2] != 3:
        raise SelfLocatorError(f"帧必须是 HxWx3 的三通道图，实际：{data.shape}")
    if data.shape[0] < 8 or data.shape[1] < 8:
        raise SelfLocatorError(f"帧尺寸过小：{data.shape}")
    return np.ascontiguousarray(data, dtype=np.uint8)


def _rgb_to_hsv(patch: np.ndarray) -> np.ndarray:
    """把 **RGB** 补丁转成 OpenCV HSV（H∈[0,180]）；本模块唯一的色相入口。

    为什么必须是 RGB2HSV：`Frame` 的通道契约是 **RGB**
    （capture/provider.py:20,74；capture/windows.py:383-385 把 GDI 的 BGRA
    转成 RGB）。历史上误用 `COLOR_BGR2HSV` 会让色相呈 `(120-H) mod 180`
    镜像，于是真实黄色的角色标记被叫成"青色"、真实青色的传送门被叫成"黄色"。
    S/V 只依赖 max/min，通道置换不变，因此该 bug 只影响色相语义。
    """
    return cv2.cvtColor(np.ascontiguousarray(patch, dtype=np.uint8), cv2.COLOR_RGB2HSV)


@dataclass(frozen=True, slots=True)
class MinimapRoi:
    """小地图在整帧中的位置（像素，原点在整帧左上角）。"""

    left: int
    top: int
    width: int
    height: int
    confidence: float
    source: str

    def __post_init__(self) -> None:
        for name, value in (
            ("left", self.left),
            ("top", self.top),
            ("width", self.width),
            ("height", self.height),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise SelfLocatorError(f"{name} 必须是整数：{value!r}")
        if self.width <= 0 or self.height <= 0:
            raise SelfLocatorError(f"小地图宽高必须为正：{self.width}x{self.height}")
        if self.left < 0 or self.top < 0:
            raise SelfLocatorError(f"小地图原点不能为负：({self.left}, {self.top})")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise SelfLocatorError(f"confidence 必须是数值：{self.confidence!r}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise SelfLocatorError(f"confidence 必须落在 [0, 1]：{self.confidence}")
        if not self.source:
            raise SelfLocatorError("source 不能为空：验收门要求日志含来源")

    @property
    def right(self) -> int:
        """右边界（不含）。"""
        return self.left + self.width

    @property
    def bottom(self) -> int:
        """下边界（不含）。"""
        return self.top + self.height

    @property
    def area(self) -> int:
        """像素面积。"""
        return self.width * self.height

    @property
    def short_side(self) -> int:
        """短边像素。"""
        return min(self.width, self.height)

    def as_roi(self) -> Roi:
        """转成 capture 的 Roi，便于统一裁剪。"""
        return Roi(left=self.left, top=self.top, width=self.width, height=self.height)

    def crop(self, frame: Frame) -> Frame:
        """按小地图区域裁剪帧。"""
        return frame.crop(self.as_roi())

    def contains(self, x: float, y: float) -> bool:
        """某个小地图内相对坐标是否落在 ROI 内。"""
        return 0.0 <= x < float(self.width) and 0.0 <= y < float(self.height)

    def __str__(self) -> str:
        return (
            f"MinimapRoi({self.left},{self.top},{self.width}x{self.height} "
            f"confidence={self.confidence:.3f} source={self.source!r})"
        )


@dataclass(frozen=True, slots=True)
class SelfPosition:
    """角色在小地图内的相对像素坐标（不是 world 坐标，也不做换算）。"""

    minimap_x: float
    minimap_y: float
    minimap: MinimapRoi
    confidence: float
    source: str
    dot_area: int
    dot_bbox: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise SelfLocatorError(f"confidence 必须是数值：{self.confidence!r}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise SelfLocatorError(f"confidence 必须落在 [0, 1]：{self.confidence}")
        if not self.source:
            raise SelfLocatorError("source 不能为空：验收门要求日志含来源")
        if self.dot_area <= 0:
            raise SelfLocatorError(f"dot_area 必须为正：{self.dot_area}")
        if not self.minimap.contains(self.minimap_x, self.minimap_y):
            raise SelfLocatorError(
                f"黄点 ({self.minimap_x}, {self.minimap_y}) 落在小地图外：{self.minimap}"
            )

    def is_confident(self, threshold: float) -> bool:
        """置信度是否达到阈值（低置信绝不触发输入）。"""
        return float(self.confidence) >= float(threshold)

    def frame_point(self) -> tuple[float, float]:
        """换算到整帧像素坐标（小地图偏移 + 相对坐标）。"""
        return (self.minimap.left + self.minimap_x, self.minimap.top + self.minimap_y)

    def as_map_input(self) -> tuple[float, float]:
        """交给 spatial 换算层的输入（小地图内相对像素，y 向下为正）。"""
        return (self.minimap_x, self.minimap_y)

    def __str__(self) -> str:
        return (
            f"SelfPosition(minimap=({self.minimap_x:.1f},{self.minimap_y:.1f}) "
            f"confidence={self.confidence:.3f} source={self.source!r} area={self.dot_area})"
        )


def _gray_and_gradients(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (灰度 float32, 归一化梯度 [0,1], 原始梯度)。

    两个梯度各有用处：归一化梯度喂给 matchTemplate / Hough（需要 [0,1] 动态范围），
    原始梯度喂给 _rect_metrics（需要尺度无关的绝对强度，见 _raw_gradient 说明）。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    magnitude = _raw_gradient(gray)
    peak = float(np.percentile(magnitude, 99.5)) if magnitude.size else 0.0
    if peak <= 1e-6:
        raise MinimapFrameNotFound("帧内没有任何梯度（可能是纯色帧）")
    return gray, np.clip(magnitude / peak, 0.0, 1.0), magnitude


def _gray_and_gradient(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (灰度 float32, 归一化梯度幅值 [0,1])。"""
    gray, grad, _ = _gray_and_gradients(bgr)
    return gray, grad


def _raw_gradient(gray: np.ndarray) -> np.ndarray:
    """未归一化的梯度幅值（Sobel 原始量）。

    为什么不直接用 _gray_and_gradient 的归一化结果：那条路径按"整帧 99.5 分位"
    缩放，缩放系数随帧内容变化（同一张小地图在 640x480 帧里峰值 481、
    在 1280x720 帧里峰值 41）。用它算"边框能量 / 内部能量"会让同一个比例
    在不同分辨率下相差十几倍——这正是"大分辨率下小地图找不到"的根因。
    原始梯度是局部的、尺度无关的物理量，边框与内部用的是同一把尺子。
    """
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(grad_x, grad_y)


def _gradient_map(bgr: np.ndarray) -> np.ndarray:
    """灰度梯度幅值，按 99.5 分位归一化到 [0, 1]（纯相对量）。"""
    return _gray_and_gradient(bgr)[1]


def _ring_template(side: int, thickness: int) -> np.ndarray:
    """生成「空心方环」模板：只有边框一圈是 1，内部全是 0。"""
    ring = np.zeros((side, side), dtype=np.float32)
    ring[:thickness, :] = 1.0
    ring[-thickness:, :] = 1.0
    ring[:, :thickness] = 1.0
    ring[:, -thickness:] = 1.0
    return ring


@dataclass(frozen=True, slots=True)
class _RectMetrics:
    """一个候选矩形的相对量指标（除 ring_energy 外全部无量纲）。"""

    side_energy_ratio: float
    border_uniformity: float
    border_contrast: float
    size_ratio: float
    aspect_ratio: float
    #: 四条边里最弱一条的绝对梯度强度（原始 Sobel 量，尺度无关）。
    ring_energy: float = 0.0
    #: 四条边各自的绝对梯度强度，顺序 (上, 下, 左, 右)。
    #: 单独留着是为了实现「容错」：真实 UI 边框常被任务框/血条挡住一条边，
    #: 此时只看 min 会把整块真小地图否决掉，看 top3 才知道"另外三条边是硬的"。
    side_energies: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    #: 三条最强边的绝对梯度均值（= 允许一条边被遮挡时的 ring_energy）。
    ring_energy_top3: float = 0.0
    #: 三条最强边相对内部能量的比值（= 允许一条边被遮挡时的 side_energy_ratio）。
    side_energy_ratio_top3: float = 0.0
    #: 第三条最强边的绝对能量。这是容错判据的**真正门槛**：
    #: 用 top3 均值会放过「只有一条边有线」的假矩形（212/3 = 70 也能过线），
    #: 而第三条边本身必须够硬，才说明"至少三条边是真实存在的"。
    ring_energy_third: float = 0.0
    #: 第三条最强边相对内部能量的比值（同上，防止内部太暗导致比值虚高）。
    side_energy_ratio_third: float = 0.0
    #: 三条最好边的均匀度均值（= 允许一条边被遮挡/污染时的 border_uniformity）。
    border_uniformity_top3: float = 0.0
    #: 三条最好边的灰度差均值（= 允许一条边被遮挡/污染时的 border_contrast）。
    border_contrast_top3: float = 0.0
    #: 四条边强度的均衡度 = 最弱边 / 最强边。
    #: 真边框的四条边来自同一圈 UI，强度天然接近；
    #: 而"遮挡块下沿"冒充边框时强度会低一个数量级，靠这个量能识破。
    side_balance: float = 0.0


@dataclass(frozen=True, slots=True)
class LocatorCandidate:
    """一个候选矩形的完整诊断信息（用于 --debug-locator 复盘）。

    这是**只读诊断数据**：它不参与决策，也不改变定位行为。
    之所以把 metrics / 淘汰原因一并带出来，是因为真实客户端上"候选有 36 个但
    全被否决"这种情况，光看最终异常根本不知道是哪一条判据把它们挡掉的。
    """

    roi: MinimapRoi
    #: 候选生成阶段给的先验分（模板匹配分 / 直线覆盖度）。
    prior: float
    #: 相对量指标；越界或退化时为 None（这类候选在生成阶段就被丢弃）。
    metrics: _RectMetrics | None
    #: 合成置信度 [0, 1]。
    confidence: float
    #: 是否通过校验。
    accepted: bool
    #: 未通过时的具体原因（中文，可直接打印给用户看）。
    reason: str
    #: 是否**严格**通过（四条边齐全，走主判据而非容错判据）。
    #: 排序时严格通过的候选优先：容错是退路，不该和"四条边都在"平起平坐。
    strict: bool = False
    #: 是否经过「补边修复」（用对边位置 + 垂直尺寸补出被遮挡的那条边）。
    #: 修复后的矩形精度高于"直接内缩"的容错候选，排序时应排在它前面。
    repaired: bool = False

    def __str__(self) -> str:
        return (
            f"({self.roi.left},{self.roi.top},{self.roi.width}x{self.roi.height}) "
            f"conf={self.confidence:.3f} {'PASS' if self.accepted else 'REJECT:' + self.reason}"
        )


@dataclass(frozen=True, slots=True)
class LocatorDiagnosis:
    """一次定位的完整诊断结果（候选列表 + 结论）。"""

    #: 帧尺寸 (height, width)。
    frame_shape: tuple[int, int]
    #: 全部候选（含被淘汰的），按 rank 从高到低排序。
    candidates: tuple[LocatorCandidate, ...]
    #: 最终选中并**通过**校验的矩形；没有任何候选通过时为 None。
    selected: MinimapRoi | None
    #: 各阶段候选数，例如 {"template": 12, "lines": 24}。
    candidate_counts: dict[str, int]
    #: 通过校验的候选数。
    passed_count: int
    #: 附加说明（例如注入模板分支无法逐候选诊断时的原因）。
    note: str = ""

    @property
    def rejected(self) -> tuple[LocatorCandidate, ...]:
        """被淘汰的候选（按 rank 排序）。"""
        return tuple(item for item in self.candidates if not item.accepted)

    def reason_histogram(self) -> dict[str, int]:
        """淘汰原因直方图：一眼看出是哪条判据在挡路。"""
        histogram: dict[str, int] = {}
        for item in self.rejected:
            histogram[item.reason] = histogram.get(item.reason, 0) + 1
        return dict(sorted(histogram.items(), key=lambda pair: -pair[1]))

    def __str__(self) -> str:
        return (
            f"LocatorDiagnosis(frame={self.frame_shape[1]}x{self.frame_shape[0]}, "
            f"candidates={len(self.candidates)}, passed={self.passed_count})"
        )


def _metrics_reject_reason(metrics: _RectMetrics) -> str:
    """给出该指标被淘汰的**第一条**具体原因（用于诊断报告）。"""
    if metrics.aspect_ratio > MAX_ASPECT_RATIO:
        return f"长宽比 {metrics.aspect_ratio:.2f} > {MAX_ASPECT_RATIO}"
    need_uniformity = MIN_BORDER_UNIFORMITY - BORDER_UNIFORMITY_SLACK
    need_contrast = MIN_BORDER_CONTRAST - BORDER_CONTRAST_SLACK
    need_energy = MIN_RING_ENERGY * OCCLUDED_RING_ENERGY_FACTOR
    need_ratio = MIN_RING_ENERGY_RATIO * OCCLUDED_RING_ENERGY_RATIO_FACTOR
    if metrics.ring_energy_third < need_energy:
        sides = "/".join(f"{value:.0f}" for value in metrics.side_energies)
        return (
            f"第三条边能量 {metrics.ring_energy_third:.1f} < {need_energy:.1f}（四边 {sides}）"
        )
    if metrics.side_energy_ratio_third < need_ratio:
        return (
            f"第三条边能量比 {metrics.side_energy_ratio_third:.2f} < {need_ratio:.2f}"
            f"（四边 min={metrics.side_energy_ratio:.2f}）"
        )
    if metrics.border_uniformity_top3 < need_uniformity:
        return (
            f"三条最好边均匀度 {metrics.border_uniformity_top3:.2f} < {need_uniformity:.2f}"
        )
    if metrics.border_contrast_top3 < need_contrast:
        return f"三条最好边灰度差 {metrics.border_contrast_top3:.3f} < {need_contrast:.3f}"
    return "（通过）"


def _rect_metrics(
    gray: np.ndarray,
    grad: np.ndarray,
    left: int,
    top: int,
    width: int,
    height: int,
    *,
    frame_short: int,
    raw_grad: np.ndarray | None = None,
) -> _RectMetrics | None:
    """算一个候选矩形的相对量指标；越界或退化时返回 None。

    raw_grad 给的是未归一化梯度，用来算尺度无关的 ring_energy；省略时退回用
    grad（调用方多半已经把原始梯度传进来了，测试里可以只传一个）。
    """
    frame_height, frame_width = int(gray.shape[0]), int(gray.shape[1])
    if width < 4 or height < 4:
        return None
    if left < 0 or top < 0 or left + width > frame_width or top + height > frame_height:
        return None

    if raw_grad is None:
        raw_grad = _raw_gradient(gray)
    band = max(1, min(3, width // 6, height // 6))
    region_gray = gray[top : top + height, left : left + width]
    region_raw = raw_grad[top : top + height, left : left + width]

    # 每条边取"该边若干行/列里最强的那一行/列"的原始梯度均值。
    # 取最大值而不是整条带平均，是因为边框常常只压住 1-2 像素，带平均会被旁边的
    # 背景稀释；取最强的那个方向则与边框厚度无关，只关心"这里有没有一条线"。
    side_lines = [
        float(region_raw[:band, :].mean(axis=1).max()),
        float(region_raw[-band:, :].mean(axis=1).max()),
        float(region_raw[:, :band].mean(axis=0).max()),
        float(region_raw[:, -band:].mean(axis=0).max()),
    ]
    inner_raw = region_raw[band + 2 : height - band - 2, band + 2 : width - band - 2]
    # 用 25 分位而不是均值/中位数衡量内部：小地图内部本来就有路、建筑、文字，
    # 均值会被少数强边缘拉高，中位数在纹理覆盖率超过一半时也会被抬起来。
    # 25 分位估计的是"内部较平的那部分"，问的正是"边框是否比内部平地更强"——
    # 这才是判断一条帧边是否存在该问的问题，且对最高 75% 的内部纹理免疫。
    interior_energy = (
        float(np.percentile(inner_raw, 25)) if inner_raw.size else float(region_raw.mean())
    )
    ring_energy = float(min(side_lines))
    side_energy_ratio = ring_energy / max(interior_energy, 1.0)
    # 容错统计：把四条边排序后丢掉最弱的一条，用剩下三条衡量"边框整体是否成立"。
    # 只在恰好一条边被 UI 元素遮挡时改变结论，四条边都强/都弱时与 min 一致。
    ordered_sides = sorted(side_lines, reverse=True)
    ring_energy_top3 = float(sum(ordered_sides[:3]) / 3.0)
    side_energy_ratio_top3 = ring_energy_top3 / max(interior_energy, 1.0)
    ring_energy_third = float(ordered_sides[2])
    side_energy_ratio_third = ring_energy_third / max(interior_energy, 1.0)
    strongest_side = float(ordered_sides[0])
    side_balance = (ring_energy / strongest_side) if strongest_side > 0.0 else 0.0

    # 四条边各自的灰度带。分开算而不是拼成一条大带，是因为一条边被遮挡时
    # 拼起来的带子中位数会被整体拉偏，把"另外三条干净的边"也一起判死。
    side_strips = [
        region_gray[:band, :].ravel(),
        region_gray[-band:, :].ravel(),
        region_gray[:, :band].ravel(),
        region_gray[:, -band:].ravel(),
    ]
    inner_gray = region_gray[band + 2 : height - band - 2, band + 2 : width - band - 2]
    interior_mean = float(inner_gray.mean()) if inner_gray.size else 0.0

    strip = np.concatenate(side_strips)
    median = float(np.median(strip)) if strip.size else 0.0
    uniformity = (
        float(np.mean(np.abs(strip - median) <= BORDER_UNIFORMITY_TOLERANCE))
        if strip.size
        else 0.0
    )
    border_mean = float(np.mean(strip)) if strip.size else 0.0
    contrast = abs(border_mean - interior_mean) / max(border_mean, interior_mean, 1.0)

    side_uniformities: list[float] = []
    side_contrasts: list[float] = []
    for side_strip in side_strips:
        if side_strip.size == 0:
            side_uniformities.append(0.0)
            side_contrasts.append(0.0)
            continue
        side_median = float(np.median(side_strip))
        side_uniformities.append(
            float(np.mean(np.abs(side_strip - side_median) <= BORDER_UNIFORMITY_TOLERANCE))
        )
        side_mean = float(np.mean(side_strip))
        side_contrasts.append(abs(side_mean - interior_mean) / max(side_mean, interior_mean, 1.0))
    # 丢掉最差的一条边再取均值：被任务框/血条压住的那条边均匀度必然崩，
    # 但它不代表"这不是小地图"。
    best_uniformity = sorted(side_uniformities, reverse=True)[:3]
    best_contrast = sorted(side_contrasts, reverse=True)[:3]
    uniformity_top3 = float(sum(best_uniformity) / len(best_uniformity))
    contrast_top3 = float(sum(best_contrast) / len(best_contrast))

    size_ratio = min(width, height) / float(max(frame_short, 1))
    aspect = max(width, height) / float(max(1, min(width, height)))
    return _RectMetrics(
        side_energy_ratio=side_energy_ratio,
        border_uniformity=uniformity,
        border_contrast=contrast,
        size_ratio=size_ratio,
        aspect_ratio=aspect,
        ring_energy=ring_energy,
        side_energies=(
            float(side_lines[0]),
            float(side_lines[1]),
            float(side_lines[2]),
            float(side_lines[3]),
        ),
        ring_energy_top3=ring_energy_top3,
        side_energy_ratio_top3=side_energy_ratio_top3,
        ring_energy_third=ring_energy_third,
        side_energy_ratio_third=side_energy_ratio_third,
        border_uniformity_top3=uniformity_top3,
        border_contrast_top3=contrast_top3,
        side_balance=side_balance,
    )


#: 允许做「补边」修复的最大长宽比。补边用的是"垂直方向的尺寸当边长"，
#: 这只有在矩形本来就接近正方形时才成立（小地图基本都是正方形）。
MAX_REPAIR_ASPECT: Final[float] = 1.15
#: 补边后的候选先验分折扣：它是推断出来的，不该和直接观测到的候选同分。
REPAIRED_PRIOR_FACTOR: Final[float] = 0.9


def _complete_weak_edge(
    gray: np.ndarray,
    grad: np.ndarray,
    raw_grad: np.ndarray,
    roi: MinimapRoi,
    *,
    frame_short: int,
) -> MinimapRoi | None:
    """把最弱的一条边用「对边位置 + 垂直方向尺寸」补回来。

    为什么需要这一步
    ----------------
    容错判据只负责"让它通过校验"，但**通过**不等于**准确**：一条边被完全
    遮住时，直线检测只能看到遮挡块下沿，选出的矩形会整体内缩（实测偏 6~12px）。
    ROI 偏一点，minimap_x/minimap_y 就跟着偏，世界坐标就跟着偏——而这种错误
    是静默的，比直接失败更危险。

    修复方式：小地图接近正方形，所以知道三条边就足以推出第四条边。
    只在"另外三条边确实够硬 + 矩形接近正方形"时动手，否则返回 None
    （没有依据就不猜，与模块整体风格一致）。
    """
    metrics = _rect_metrics(
        gray, grad, roi.left, roi.top, roi.width, roi.height,
        frame_short=frame_short, raw_grad=raw_grad,
    )
    if metrics is None:
        return None
    if metrics.aspect_ratio > MAX_REPAIR_ASPECT:
        return None
    sides = metrics.side_energies
    weakest = min(range(4), key=lambda index: sides[index])
    others = [sides[index] for index in range(4) if index != weakest]
    # 三条边都必须够硬，才有资格推断第四条。
    if min(others) < MIN_RING_ENERGY:
        return None
    left, top, width, height = roi.left, roi.top, roi.width, roi.height
    if weakest == 0:  # 上边：下沿已知，用宽度当边长
        new_top = top + height - width
        new_height = width
        new_left, new_width = left, width
    elif weakest == 1:  # 下边：上沿已知
        new_top = top
        new_height = width
        new_left, new_width = left, width
    elif weakest == 2:  # 左边：右沿已知
        new_left = left + width - height
        new_width = height
        new_top, new_height = top, height
    else:  # 右边：左沿已知
        new_left = left
        new_width = height
        new_top, new_height = top, height
    if new_left < 0 or new_top < 0:
        return None
    if new_left + new_width > gray.shape[1] or new_top + new_height > gray.shape[0]:
        return None
    if (new_left, new_top, new_width, new_height) == (left, top, width, height):
        return None
    return MinimapRoi(
        left=int(new_left),
        top=int(new_top),
        width=int(new_width),
        height=int(new_height),
        confidence=roi.confidence,
        source=roi.source,
    )


def _weakest_side(metrics: _RectMetrics) -> int:
    """返回最弱那条边的下标（0=上, 1=下, 2=左, 3=右）。"""
    sides = metrics.side_energies
    return min(range(4), key=lambda index: sides[index])


def _repair_is_credible(repaired: _RectMetrics | None, *, weakest_side: int) -> bool:
    """判断"补边"结果是否可信。

    补出来的那条边本来就是被遮挡的，它当然不可能变强——所以不能要求修复后的
    矩形通过严格判据。可信的标准是：**另外三条边依然坚硬且来自同一圈边框**。

    这样既能挡住"用错误的垂直尺寸瞎补"的情况（补出来的矩形三条边对不上真边框，
    能量会塌），又不会因为那条注定缺席的边而把正确修复否掉。
    """
    if repaired is None:
        return False
    if repaired.aspect_ratio > MAX_REPAIR_ASPECT:
        return False
    others = [repaired.side_energies[index] for index in range(4) if index != weakest_side]
    if min(others) < MIN_RING_ENERGY:
        return False
    # 另外三条边之间也要大致均衡（同源边框）。
    strongest = max(others)
    if strongest <= 0.0 or min(others) / strongest < MIN_SIDE_BALANCE:
        return False
    # 被补的那条边必须确实是弱的：如果它反而变强了，说明补错了方向。
    if repaired.side_energies[weakest_side] > min(others) * MIN_SIDE_BALANCE:
        return False
    return True


def _clip01(value: float) -> float:
    """把浮点数夹到 [0, 1]。"""
    return float(min(max(value, 0.0), 1.0))


def _metrics_confidence(metrics: _RectMetrics, *, tolerant: bool = False) -> float:
    """把相对量指标合成 [0,1] 置信度（加权平均，权重和为 1）。

    tolerant=False（默认）：只看四条边齐全的原始指标。这是**忠实**的评分——
    一个内缩几像素的假矩形外圈有两条边是假的，它的分数就该低一些。
    tolerant=True：改用"丢掉最差一条边"的指标，供容错通道使用。

    为什么不做成两者取 max：实测发现 max 会把内缩假矩形的分数从 0.865 抬到 1.0
    （它的 top3 均匀度恰好满分），于是靠面积权重反超真正的边框。
    容错只该影响"能不能过"，不该影响"哪个更好"。
    """
    if tolerant:
        energy_ratio = metrics.side_energy_ratio_top3
        uniformity_ratio = metrics.border_uniformity_top3
        contrast_ratio = metrics.border_contrast_top3
    else:
        energy_ratio = metrics.side_energy_ratio
        uniformity_ratio = metrics.border_uniformity
        contrast_ratio = metrics.border_contrast
    energy = _clip01((energy_ratio - MIN_RING_ENERGY_RATIO) / 12.0)
    uniformity = _clip01((uniformity_ratio - 0.55) / 0.45)
    contrast = _clip01(contrast_ratio / 0.20)
    size = _clip01((metrics.size_ratio - 0.12) / 0.25)
    return _clip01(0.35 * energy + 0.25 * uniformity + 0.20 * contrast + 0.20 * size)


def _metrics_pass_strict(metrics: _RectMetrics) -> bool:
    """主判据：四条边齐全且相对量干净（合成帧、干净 UI 走这条）。

    这是"最高标准"，也是排序时的优先项——四个判据一个都不能打折。
    """
    return (
        metrics.ring_energy >= MIN_RING_ENERGY
        and metrics.side_energy_ratio >= MIN_RING_ENERGY_RATIO
        and metrics.border_uniformity >= MIN_BORDER_UNIFORMITY
        and metrics.border_contrast >= MIN_BORDER_CONTRAST
        and metrics.aspect_ratio <= MAX_ASPECT_RATIO
        # 四条边强度必须大致相当：一条强度只有别人 16% 的"边"不是边框，
        # 而是遮挡块的下沿——它能让 min() 过关，却把 ROI 整体拉偏。
        and metrics.side_balance >= MIN_SIDE_BALANCE
    )


def _metrics_pass(metrics: _RectMetrics) -> bool:
    """三条相对判据 + 长宽比，全部通过才算可信小地图。

    相对判据（比例、均匀度、灰度差）负责排除"内部同样纹理丰富"的假矩形；
    绝对判据 ring_energy 负责排除"整块区域都很平"的假矩形——后者在小地图
    内部纹理密集时相对比例会失效，只有绝对强度能证明这里真的有一条边框。

    容错（真实客户端实测反馈）
    ------------------------
    合成帧上四条边都干干净净，判据可以卡得很死；真实 UI 上不是这样：
    - 任务框/血条/聊天框会压住小地图的**一条边**，min(四条边) 直接掉到 0；
    - 小地图内部有建筑、道路、文字，会污染外圈采样，均匀度与灰度差被拉低。
    因此这里允许"一条边失效 + 相对量留余量"，但仍然要求**绝对能量**达标——
    放宽的是"形状是否漂亮"，不是"这里到底有没有线"。
    """
    if metrics.aspect_ratio > MAX_ASPECT_RATIO:
        return False
    if _metrics_pass_strict(metrics):
        return True
    # 容错判据：允许 MAX_OCCLUDED_SIDES 条边被遮挡或被内部纹理污染。
    #
    # 关键：门槛卡在**第三条最强边**上，而不是三条边的均值。
    # 均值会被一条特别强的边掩盖——实测出现过 0/0/0/212 的假矩形，
    # 212/3 = 70 远高于门槛，但它其实只有一条边，根本不是小地图边框。
    # 要求"第三条边本身够硬"，才等价于"至少三条边真实存在"。
    return (
        metrics.ring_energy_third >= MIN_RING_ENERGY * OCCLUDED_RING_ENERGY_FACTOR
        and metrics.side_energy_ratio_third
        >= MIN_RING_ENERGY_RATIO * OCCLUDED_RING_ENERGY_RATIO_FACTOR
        and metrics.border_uniformity_top3
        >= MIN_BORDER_UNIFORMITY - BORDER_UNIFORMITY_SLACK
        and metrics.border_contrast_top3 >= MIN_BORDER_CONTRAST - BORDER_CONTRAST_SLACK
    )


def _cluster_lines(entries: list[tuple[int, int, int]]) -> list[dict[str, float]]:
    """把同一位置的多条线段聚成一条（合并跨度）。"""
    clusters: list[dict[str, float]] = []
    for position, low, high in sorted(entries):
        if clusters and abs(clusters[-1]["pos"] - position) <= LINE_CLUSTER_TOLERANCE:
            current = clusters[-1]
            current["pos"] = (current["pos"] * current["count"] + position) / (current["count"] + 1)
            current["count"] += 1.0
            current["low"] = float(min(current["low"], low))
            current["high"] = float(max(current["high"], high))
        else:
            clusters.append(
                {"pos": float(position), "low": float(low), "high": float(high), "count": 1.0}
            )
    for cluster in clusters:
        cluster["length"] = cluster["high"] - cluster["low"]
    return clusters


class MinimapFrameLocator:
    """用「多尺度梯度环模板匹配 + 直线组装」找到小地图外框（无绝对 BGR 常量）。"""

    def __init__(
        self,
        *,
        template: Template | None = None,
        matcher: TemplateMatcher | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        min_side: int = DEFAULT_MIN_MINIMAP_SIDE,
        min_ratio: float = DEFAULT_MIN_MINIMAP_RATIO,
        max_ratio: float = DEFAULT_MAX_MINIMAP_RATIO,
        ring_thickness_ratio: float = DEFAULT_RING_THICKNESS_RATIO,
        scale_steps: int = 12,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise SelfLocatorError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        if min_side < 8:
            raise SelfLocatorError(f"min_side 至少为 8：{min_side}")
        if not 0.0 < min_ratio <= 1.0:
            raise SelfLocatorError(f"min_ratio 必须落在 (0, 1]：{min_ratio}")
        if not 0.0 < max_ratio <= 1.0:
            raise SelfLocatorError(f"max_ratio 必须落在 (0, 1]：{max_ratio}")
        if min_ratio >= max_ratio:
            raise SelfLocatorError(f"min_ratio 必须小于 max_ratio：{min_ratio} >= {max_ratio}")
        if not 0.0 < ring_thickness_ratio <= 0.25:
            raise SelfLocatorError(
                f"ring_thickness_ratio 必须落在 (0, 0.25]：{ring_thickness_ratio}"
            )
        if scale_steps < 1:
            raise SelfLocatorError(f"scale_steps 至少为 1：{scale_steps}")
        if template is not None and not isinstance(template, Template):
            raise SelfLocatorError(f"template 必须是 Template，实际：{type(template).__name__}")
        self._template = template
        self._matcher = (
            TemplateMatcher(min_confidence=min_confidence) if matcher is None else matcher
        )
        self._min_confidence = float(min_confidence)
        self._min_side = int(min_side)
        self._min_ratio = float(min_ratio)
        self._max_ratio = float(max_ratio)
        self._ring_thickness_ratio = float(ring_thickness_ratio)
        self._scale_steps = int(scale_steps)

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    @property
    def has_template(self) -> bool:
        """是否使用调用方注入的外框模板。"""
        return self._template is not None

    def locate(self, frame: Frame) -> MinimapRoi:
        """定位小地图；找不到可信外框时抛 MinimapFrameNotFound（绝不猜）。"""
        bgr = _as_bgr_array(frame)
        if self._template is not None:
            return self._locate_by_template(frame, bgr)
        return self._locate_by_structure(bgr)

    def _locate_by_template(self, frame: Frame, bgr: np.ndarray) -> MinimapRoi:
        """调用方给了外框截图：走既有模板匹配。"""
        assert self._template is not None
        try:
            detections = self._matcher.match(frame, self._template)
        except TemplateMatchError as exc:
            raise MinimapFrameNotFound(f"外框模板匹配失败：{exc}") from exc
        if not detections:
            raise MinimapFrameNotFound(f"帧内未找到小地图外框模板 {self._template.name!r}")
        best = max(detections, key=lambda item: float(item.confidence or 0.0))
        confidence = float(best.confidence or 0.0)
        if confidence < self._min_confidence:
            raise MinimapFrameNotFound(
                f"外框模板置信度 {confidence:.3f} 低于阈值 {self._min_confidence}"
            )
        bbox = best.bbox
        roi = MinimapRoi(
            left=int(bbox.left),
            top=int(bbox.top),
            width=int(bbox.width),
            height=int(bbox.height),
            confidence=confidence,
            source=SOURCE_MINIMAP_TEMPLATE,
        )
        return roi

    def _locate_by_structure(self, bgr: np.ndarray) -> MinimapRoi:
        """模板匹配 + 直线组装两路候选，统一用相对量打分后取最优。"""
        diagnosis = self.diagnose(bgr)
        if diagnosis.selected is None:
            raise MinimapFrameNotFound(self._failure_message(diagnosis))
        return diagnosis.selected

    @staticmethod
    def _failure_message(diagnosis: LocatorDiagnosis) -> str:
        """把诊断结果压成一句可执行的错误信息（不再只是"候选数 36"）。"""
        head = (
            f"没有任何候选矩形通过相对量校验（候选数 {len(diagnosis.candidates)}，"
            f"通过 0 个）"
        )
        histogram = diagnosis.reason_histogram()
        if not histogram:
            return head
        top = list(histogram.items())[:3]
        detail = "；".join(f"{reason} x{count}" for reason, count in top)
        return f"{head}。主要淘汰原因：{detail}"

    def diagnose(self, bgr: np.ndarray) -> LocatorDiagnosis:
        """跑完整的候选生成 + 打分流程，并**保留全部候选**（含被淘汰的）。

        这是给 --debug-locator 用的只读入口：定位行为与 _locate_by_structure
        完全一致（后者就是调它），但把每个候选的指标与淘汰原因都带出来了。
        """
        gray, grad, raw_grad = _gray_and_gradients(bgr)
        frame_height, frame_width = int(gray.shape[0]), int(gray.shape[1])
        frame_short = min(frame_height, frame_width)

        # 第一优先：暗色内容区直检。实测这是唯一能稳定框住真实小地图的路径，
        # 而梯度环匹配会被主视图的大面积雪白地形骗走（518x518 误报）。
        panel = _find_dark_panel(bgr)
        if panel is not None:
            panel_roi, panel_prior = panel
            metrics = _rect_metrics(
                gray,
                grad,
                panel_roi.left,
                panel_roi.top,
                panel_roi.width,
                panel_roi.height,
                frame_short=frame_short,
                raw_grad=raw_grad,
            )
            panel_confidence = 0.0 if metrics is None else _metrics_confidence(
                metrics, tolerant=True
            )
            panel_confidence = _clip01(max(panel_confidence, panel_prior))
            if panel_confidence >= self._min_confidence:
                selected = MinimapRoi(
                    left=panel_roi.left,
                    top=panel_roi.top,
                    width=panel_roi.width,
                    height=panel_roi.height,
                    confidence=panel_confidence,
                    source=SOURCE_MINIMAP_PANEL,
                )
                return LocatorDiagnosis(
                    frame_shape=(frame_height, frame_width),
                    candidates=(
                        LocatorCandidate(
                            roi=selected,
                            prior=panel_prior,
                            metrics=metrics,
                            confidence=panel_confidence,
                            accepted=True,
                            reason="暗色内容区直检（面板先验）",
                            strict=True,
                        ),
                    ),
                    selected=selected,
                    candidate_counts={"panel": 1, "template": 0, "lines": 0},
                    passed_count=1,
                    note="命中暗色内容区先验，跳过梯度候选",
                )

        # 两条候选路径都吃原始梯度：归一化梯度会被"整帧 99.5 分位"缩放，
        # 大分辨率下背景噪声被抬到和真边框一个量级，匹配/Hough 全被噪声淹没。
        template_candidates = self._template_candidates(
            raw_grad, frame_width, frame_height, frame_short
        )
        line_candidates = self._line_candidates(
            raw_grad, frame_width, frame_height, frame_short
        )
        counts = {"template": len(template_candidates), "lines": len(line_candidates)}
        raw_candidates = template_candidates + line_candidates
        if not raw_candidates:
            return LocatorDiagnosis(
                frame_shape=(frame_height, frame_width),
                candidates=(),
                selected=None,
                candidate_counts=counts,
                passed_count=0,
            )

        scored: list[tuple[float, LocatorCandidate]] = []
        for roi, prior in raw_candidates:
            metrics = _rect_metrics(
                gray,
                grad,
                roi.left,
                roi.top,
                roi.width,
                roi.height,
                frame_short=frame_short,
                raw_grad=raw_grad,
            )
            if metrics is None:
                scored.append(
                    (
                        0.0,
                        LocatorCandidate(
                            roi=roi,
                            prior=prior,
                            metrics=None,
                            confidence=0.0,
                            accepted=False,
                            reason="矩形退化（过小或越界）",
                        ),
                    )
                )
                continue
            strict = _metrics_pass_strict(metrics)
            # 均衡度不足 = 有一条边是假的（遮挡块下沿冒充边框）。此时先尝试把
            # 那条边补回来，否则选出的 ROI 会整体偏移——这是静默的坐标误差，
            # 比直接失败更危险。注意这里不能只看"严格不通过"：假边强度 83
            # 也能过 min 门槛 24，严格判据原本会误判为"四条边都在"。
            repair_note = ""
            needs_repair = metrics.side_balance < MIN_SIDE_BALANCE
            if not strict or needs_repair:
                repaired = _complete_weak_edge(
                    gray, grad, raw_grad, roi, frame_short=frame_short
                )
                if repaired is not None:
                    repaired_metrics = _rect_metrics(
                        gray,
                        grad,
                        repaired.left,
                        repaired.top,
                        repaired.width,
                        repaired.height,
                        frame_short=frame_short,
                        raw_grad=raw_grad,
                    )
                    if _repair_is_credible(repaired_metrics, weakest_side=_weakest_side(metrics)):
                        metrics = repaired_metrics
                        roi = repaired
                        # 注意：不置 strict=True。补边后的矩形有一条边是推断出来的，
                        # 它不是"四条边都观测到了"，评分要用容错口径，
                        # 否则会因为它本来就缺的那条边而被扣分。
                        repair_note = "（补边修复）"
            # 严格通过用严格分；容错通过（含补边修复）用 top3 分。
            # 补边后的矩形那条边确实是被遮挡的，用严格口径评分等于因为它
            # "本来就缺"而惩罚它，反而会让"假边冒充"的候选赢下竞争。
            confidence = min(_metrics_confidence(metrics, tolerant=not strict), 1.0)
            passed = strict or _metrics_pass(metrics)
            reason = "（通过）"
            if not passed:
                reason = _metrics_reject_reason(metrics)
            elif confidence < self._min_confidence:
                passed = False
                strict = False
                reason = f"置信度 {confidence:.3f} < 阈值 {self._min_confidence:.2f}"
            elif not strict:
                reason = "（容错通过：一条边被遮挡/污染）"
            if passed and repair_note:
                reason = f"（通过{repair_note}）"
            # 面积占比作为弱先验：真实小地图是帧内最大的一块矩形。
            area_weight = 1.0 + roi.area / float(frame_width * frame_height)
            rank = confidence * area_weight * (0.75 + 0.25 * prior)
            scored.append(
                (
                    rank,
                    LocatorCandidate(
                        roi=roi,
                        prior=prior,
                        metrics=metrics,
                        confidence=confidence,
                        accepted=passed,
                        reason=reason,
                        strict=strict,
                        repaired=bool(repair_note),
                    ),
                )
            )

        # 按 rank 从高到低排，方便人工复盘时第一眼看到"最像的那几个为什么被拒"。
        scored.sort(key=lambda pair: -pair[0])
        ordered = tuple(item for _, item in scored)
        passed_items = [item for item in ordered if item.accepted]
        selected: MinimapRoi | None = None
        if passed_items:
            # 优先级：严格通过 > 补边修复 > 纯容错。
            # - 严格通过：四条边都亲眼看到了，最可信；
            # - 补边修复：三条边亲眼看到 + 一条按几何推断，精度高于"内缩"；
            # - 纯容错：有一条边是假的却直接采信，只在前两者都没有时才用。
            for selector in (
                lambda item: item.strict,
                lambda item: item.repaired,
            ):
                preferred = [item for item in passed_items if selector(item)]
                if preferred:
                    break
            else:
                preferred = passed_items
            top = preferred[0]
            selected = MinimapRoi(
                left=top.roi.left,
                top=top.roi.top,
                width=top.roi.width,
                height=top.roi.height,
                confidence=top.confidence,
                source=top.roi.source,
            )
        return LocatorDiagnosis(
            frame_shape=(frame_height, frame_width),
            candidates=ordered,
            selected=selected,
            candidate_counts=counts,
            passed_count=len(passed_items),
        )

    def _template_candidates(
        self,
        grad: np.ndarray,
        frame_width: int,
        frame_height: int,
        frame_short: int,
    ) -> list[tuple[MinimapRoi, float]]:
        """多尺度环模板匹配（OpenCV matchTemplate）产出候选矩形。

        传进来的 grad 必须是**原始**梯度：TM_CCORR_NORMED 对整体缩放不敏感，
        但对"被分位归一化后背景噪声被放大"非常敏感。
        """
        lo_side = max(self._min_side, int(frame_short * self._min_ratio))
        hi_side = int(frame_short * self._max_ratio)
        if lo_side >= hi_side:
            return []
        sides = np.unique(np.linspace(lo_side, hi_side, num=self._scale_steps).astype(np.int64))
        out: list[tuple[MinimapRoi, float]] = []
        for side in sides:
            side_value = int(side)
            thickness = max(1, int(round(side_value * self._ring_thickness_ratio)))
            if thickness >= side_value // 3:
                continue
            ring = _ring_template(side_value, thickness)
            if ring.shape[0] > grad.shape[0] or ring.shape[1] > grad.shape[1]:
                continue
            response = cv2.matchTemplate(grad, ring, cv2.TM_CCORR_NORMED)
            peaks = self._top_peaks(response, side_value)
            for score, left, top in peaks:
                if left + side_value > frame_width or top + side_value > frame_height:
                    continue
                out.append(
                    (
                        MinimapRoi(
                            left=int(left),
                            top=int(top),
                            width=side_value,
                            height=side_value,
                            confidence=_clip01(score),
                            source=SOURCE_MINIMAP_FRAME,
                        ),
                        _clip01(score),
                    )
                )
        return out

    @staticmethod
    def _top_peaks(
        response: np.ndarray, side: int
    ) -> list[tuple[float, int, int]]:
        """在响应图里取若干个互相抑制过的峰值（避免同一处重复）。"""
        work = np.array(response, dtype=np.float32, copy=True)
        peaks: list[tuple[float, int, int]] = []
        suppress = max(4, side // 3)
        for _ in range(TEMPLATE_PEAKS_PER_SCALE):
            _, score, _, location = cv2.minMaxLoc(work)
            if not np.isfinite(score):
                break
            left, top = int(location[0]), int(location[1])
            peaks.append((float(score), left, top))
            work[
                max(0, top - suppress) : top + suppress + 1,
                max(0, left - suppress) : left + suppress + 1,
            ] = -1.0
        return peaks

    def _line_candidates(
        self,
        grad: np.ndarray,
        frame_width: int,
        frame_height: int,
        frame_short: int,
    ) -> list[tuple[MinimapRoi, float]]:
        """用 HoughLinesP 的长直线组装矩形候选（补足尺度取错时的鲁棒性）。

        同样必须用原始梯度：归一化后 99.5 分位以下全被压成小数，再乘 255 取整，
        背景噪声会被抬过 Otsu 阈值，Hough 只能看到横贯整帧的噪声线。
        """
        grad8 = np.clip(grad, 0.0, 255.0).astype(np.uint8)
        otsu, _ = cv2.threshold(grad8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edge = cv2.threshold(grad8, max(20, int(otsu * 0.6)), 255, cv2.THRESH_BINARY)[1]
        min_len = max(16, int(frame_short * LINE_MIN_SIDE_RATIO))
        max_len = int(frame_short * self._max_ratio)
        lines = cv2.HoughLinesP(
            edge,
            1,
            np.pi / 180,
            threshold=max(20, min_len // 3),
            minLineLength=min_len,
            maxLineGap=max(4, frame_short // 80),
        )
        if lines is None:
            return []
        horizontal: list[tuple[int, int, int]] = []
        vertical: list[tuple[int, int, int]] = []
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            if abs(y2i - y1i) <= 2 and abs(x2i - x1i) >= min_len:
                horizontal.append((min(y1i, y2i), min(x1i, x2i), max(x1i, x2i)))
            elif abs(x2i - x1i) <= 2 and abs(y2i - y1i) >= min_len:
                vertical.append((min(x1i, x2i), min(y1i, y2i), max(y1i, y2i)))
        rows = _cluster_lines(horizontal)
        cols = _cluster_lines(vertical)
        return self._assemble_rects(rows, cols, min_len, max_len)

    @staticmethod
    def _assemble_rects(
        rows: list[dict[str, float]],
        cols: list[dict[str, float]],
        min_len: int,
        max_len: int,
    ) -> list[tuple[MinimapRoi, float]]:
        """把成对的水平/垂直线组装成矩形，并检查四条边的覆盖度。"""
        out: list[tuple[MinimapRoi, float]] = []

        def coverage(
            side_position: float,
            span: tuple[float, float],
            lines_: list[dict[str, float]],
        ) -> float:
            best = 0.0
            for line in lines_:
                if abs(line["pos"] - side_position) <= 4.0:
                    overlap = min(line["high"], span[1]) - max(line["low"], span[0])
                    best = max(best, overlap / max(1.0, span[1] - span[0]))
            return best

        def flush(left: float, top: float, right: float, bottom: float, cov: float) -> None:
            width = int(round(right - left))
            height = int(round(bottom - top))
            if width < min_len or height < min_len:
                return
            if max(width, height) > max_len:
                return
            out.append(
                (
                    MinimapRoi(
                        left=max(0, int(round(left))),
                        top=max(0, int(round(top))),
                        width=width,
                        height=height,
                        confidence=_clip01(cov),
                        source=SOURCE_MINIMAP_LINES,
                    ),
                    _clip01(cov),
                )
            )

        for index in range(len(rows)):
            for other_index in range(index + 1, len(rows)):
                top_row, bottom_row = rows[index], rows[other_index]
                height = bottom_row["pos"] - top_row["pos"]
                if height < min_len or height > max_len:
                    continue
                low = max(top_row["low"], bottom_row["low"])
                high = min(top_row["high"], bottom_row["high"])
                if high - low < min_len:
                    continue
                cov_left = coverage(low, (top_row["pos"], bottom_row["pos"]), cols)
                cov_right = coverage(high, (top_row["pos"], bottom_row["pos"]), cols)
                if min(cov_left, cov_right) < LINE_MIN_COVERAGE:
                    continue
                flush(low, top_row["pos"], high, bottom_row["pos"], min(cov_left, cov_right))

        for index in range(len(cols)):
            for other_index in range(index + 1, len(cols)):
                left_col, right_col = cols[index], cols[other_index]
                width = right_col["pos"] - left_col["pos"]
                if width < min_len or width > max_len:
                    continue
                low = max(left_col["low"], right_col["low"])
                high = min(left_col["high"], right_col["high"])
                if high - low < min_len:
                    continue
                cov_top = coverage(low, (left_col["pos"], right_col["pos"]), rows)
                cov_bottom = coverage(high, (left_col["pos"], right_col["pos"]), rows)
                if min(cov_top, cov_bottom) < LINE_MIN_COVERAGE:
                    continue
                flush(left_col["pos"], low, right_col["pos"], high, min(cov_top, cov_bottom))
        return out

    def __str__(self) -> str:
        return (
            f"MinimapFrameLocator(template={self._template is not None}, "
            f"min_confidence={self._min_confidence})"
        )


@dataclass(frozen=True, slots=True)
class MinimapLock:
    """第一层输出：稳定锁定的小地图 UI 窗口 + 内容区。

    区分两个框是必要的（实测）：

    - ``window``：整个白色 UI 窗口（含标题栏/按钮），实测 (12,35) 134x126；
    - ``content``：内部深色地图内容区，实测 (17,63) 124x85。

    第三层坐标换算**必须**用 ``content``（比例尺只对地图内容区有意义）。
    """

    window: MinimapRoi
    content: MinimapRoi
    #: 第一层的原始候选（含质量指标，供诊断）。
    candidate: WhiteFrameCandidate | None = None
    #: 是否来自上一帧的回退（说明本帧第一层没找到可信框）。
    reused_previous: bool = False

    def __str__(self) -> str:
        tail = "（沿用上一帧）" if self.reused_previous else ""
        return f"MinimapLock(window={self.window}, content={self.content}){tail}"


@dataclass(frozen=True, slots=True)
class MarkerFix:
    """第二层输出：角色标记在小地图**内容区**内的质心像素坐标。"""

    px: float
    py: float
    area: int
    bbox: tuple[int, int, int, int]
    confidence: float
    source: str
    content: MinimapRoi

    def as_map_input(self) -> tuple[float, float]:
        """交给第三层（spatial）换算的输入：内容区内相对像素。"""
        return (self.px, self.py)

    def __str__(self) -> str:
        return (
            f"MarkerFix(({self.px:.2f},{self.py:.2f}) area={self.area} "
            f"confidence={self.confidence:.3f} source={self.source!r} "
            f"content={self.content.width}x{self.content.height})"
        )


def _validate_manual_window(
    window: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """校验手动小地图窗口，返回规范化元组或 None。

    单独成函数是为了**在构造期就报错**，而不是等到真机跑到一半才发现框写错了。
    真机测试每次都要老板开游戏配合，构造期报错能省掉一整轮往返。
    """
    if window is None:
        return None
    try:
        left, top, width, height = (int(v) for v in window)
    except (TypeError, ValueError) as exc:
        raise SelfLocatorError(f"手动窗口必须是 4 个整数 (x, y, w, h)：{window!r}") from exc
    if left < 0 or top < 0:
        raise SelfLocatorError(f"手动窗口的 x/y 不能为负：{window!r}")
    if width < MIN_MANUAL_WINDOW_SIDE or height < MIN_MANUAL_WINDOW_SIDE:
        raise SelfLocatorError(
            f"手动窗口太小（至少 {MIN_MANUAL_WINDOW_SIDE}px）：{window!r}；"
            "小地图至少有这么宽，填错了请重新量"
        )
    return (left, top, width, height)


class MinimapPipeline:
    """**分层解耦的小地图定位流水线**（第一层 + 第二层，不含世界坐标换算）。

    设计目标：**单点故障不崩溃**。三层各自独立、可单独测试、可单独降级：

    | 层 | 职责 | 输入 | 输出 | 失败时 |
    | --- | --- | --- | --- | --- |
    | 第一层 | 锁定小地图 UI 窗口 | 整帧 RGB | ``MinimapLock`` | 用上一帧的框校验后回退 |
    | 第二层 | 角色标记质心 | 内容区 RGB | ``MarkerFix`` | 抛 ``SelfMarkerNotFound`` |
    | 第三层 | 像素 -> 世界坐标 | ``MarkerFix`` + 标定 | ``Coordinate`` | 由 spatial 层负责 |

    关键设计（针对实测暴露的问题）：

    - **第一层优先用白色 UI 边框**（``find_white_frame``）：实测 8/8 帧稳定
      命中，四边白占比 0.985~1.000。梯度检测降级为兜底，因为它会被主视图的
      雪白地形骗走（实测报成盖在静态地形上的 203x203）。
    - **回退不是随便找一个框**：本帧没找到可信白框时，用**上一帧成功锁定的**
      框重新校验（四边白占比 + 内部深色占比仍然达标）才采纳；否则如实报错。
    - **内容区与窗口分离**：第三层换算只用内容区，避免把标题栏高度算进比例尺。
    """

    def __init__(
        self,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        search_ratio: float = WHITE_SEARCH_RATIO,
        min_edge_fraction: float = WHITE_MIN_EDGE_FRACTION,
        min_dark_fraction: float = WHITE_MIN_DARK_FRACTION,
        min_marker_area: int = DEFAULT_MIN_MARKER_AREA,
        min_solidity: float = DEFAULT_MIN_SOLIDITY,
        fallback_to_structure: bool = False,
        manual_window: tuple[int, int, int, int] | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise SelfLocatorError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        if not 0.0 <= min_edge_fraction <= 1.0:
            raise SelfLocatorError(
                f"min_edge_fraction 必须落在 [0, 1]：{min_edge_fraction}"
            )
        if not 0.0 <= min_dark_fraction <= 1.0:
            raise SelfLocatorError(
                f"min_dark_fraction 必须落在 [0, 1]：{min_dark_fraction}"
            )
        if min_marker_area < 1:
            raise SelfLocatorError(f"min_marker_area 至少为 1：{min_marker_area}")
        if not 0.0 <= min_solidity <= 1.0:
            raise SelfLocatorError(f"min_solidity 必须落在 [0, 1]：{min_solidity}")
        self._min_confidence = float(min_confidence)
        self._search_ratio = float(search_ratio)
        self._min_edge_fraction = float(min_edge_fraction)
        self._min_dark_fraction = float(min_dark_fraction)
        self._min_marker_area = int(min_marker_area)
        self._min_solidity = float(min_solidity)
        self._fallback_to_structure = bool(fallback_to_structure)
        # **手动指定的小地图窗口**（x, y, w, h），优先级高于一切自动检测。
        #
        # 为什么需要它：自动检测要求"白框 + 深色内部"同时成立，
        # 而私服/不同分辨率/不同 UI 主题下这个前提可能根本不成立
        # （2026-11-28 真机实测：白框检测在老板的画面上完全失效）。
        # 此时让用户手动框一次，比继续猜要可靠得多。
        #
        # 这也是 AI3 参考实现的做法（`MinimapTracker.set_manual_inner_box`，
        # `tracker.py:226`）：手动框由用户负责确认，不参与自动可信度淘汰。
        self._manual_window = _validate_manual_window(manual_window)
        # 上一帧**成功锁定**的窗口：第一层失败时的唯一回退依据。
        self._last_lock: MinimapLock | None = None
        self._structure_locator = MinimapFrameLocator(min_confidence=min_confidence)

    @property
    def last_lock(self) -> MinimapLock | None:
        """上一帧成功锁定的结果（供诊断/测试）。"""
        return self._last_lock

    def reset(self) -> None:
        """清空历史（换地图/重新标定后调用）。"""
        self._last_lock = None

    # ------------------------------------------------------------------ 第一层

    def lock(self, frame: Frame) -> MinimapLock:
        """**第一层**：锁定小地图 UI 窗口；失败时用上一帧的框校验后回退。

        回退规则（关键：不是随便找一个框）：

        1. 本帧白框检测成功 -> 采纳，并记录为 ``last_lock``；
        2. 本帧失败、但有上一帧的框 -> 用**当前帧**重新校验那个框
           （四边白占比 + 内部深色占比仍然达标）-> 达标才采纳并标记
           ``reused_previous=True``；
        3. 都不行 -> 默认直接抛 ``MinimapFrameNotFound``（绝不返回猜的框）。

        **梯度兜底默认关闭**（fallback_to_structure=False）：旧结构定位器（梯度/直线）
        会把登录界面背景、雪山地形等误报成小地图（实测 321x321/518x518/282x282）。
        仅当调用方**已确认当前窗口是游戏主窗口、小地图应当存在**时才可显式开启；
        开启后仍要过 ``_structure_fallback_plausible`` 的合理性校验，登录界面必须不触发。
        """
        bgr = _as_bgr_array(frame)

        # **手动窗口优先**：用户明确指定了就不再猜。
        # 但要做一次尺寸越界校验——画面分辨率变了要如实报错，不能拿旧框硬套。
        if self._manual_window is not None:
            return self._lock_from_manual(bgr)

        candidate = find_white_frame(
            bgr,
            search_ratio=self._search_ratio,
            min_edge_fraction=self._min_edge_fraction,
            min_dark_fraction=self._min_dark_fraction,
        )
        if candidate is not None:
            lock = self._build_lock(bgr, candidate)
            self._last_lock = lock
            return lock

        # 本帧白框失败：用上一帧的框在当前帧上重新校验。
        previous = self._last_lock
        if previous is not None and self._revalidate(bgr, previous):
            reused = MinimapLock(
                window=previous.window,
                content=previous.content,
                candidate=previous.candidate,
                reused_previous=True,
            )
            LOGGER.info("第一层白框失败，但上一帧的框在本帧仍通过校验，沿用：%s", reused)
            return reused

        # 兜底：旧的结构化路径（梯度/直线）。默认关闭；显式开启时还要过合理性校验。
        # 关闭原因：登录界面/非游戏画面里梯度候选会抢答出 321x321 等假框，
        # 下游会在错误区域找标记，得到错误坐标——错误坐标比失败更危险。
        if self._fallback_to_structure:
            try:
                roi = self._structure_locator.locate(frame)
            except MinimapFrameNotFound:
                pass
            else:
                if self._structure_fallback_plausible(bgr, roi):
                    LOGGER.info("第一层白框失败，退回结构化外框定位：%s", roi)
                    lock = MinimapLock(window=roi, content=roi, candidate=None)
                    self._last_lock = lock
                    return lock
                LOGGER.warning("结构化外框定位结果未通过合理性校验，拒绝采纳：%s", roi)

        raise MinimapFrameNotFound(
            "第一层未能锁定小地图白色 UI 边框（左上象限内没有可信的白色矩形，"
            "且没有可复用的上一帧外框）"
        )

    def _lock_from_manual(self, bgr: np.ndarray) -> MinimapLock:
        """用手动指定的窗口构造锁（跳过全部自动检测）。

        只做一件事：校验窗口是否还在画面内。分辨率变了就如实报错，
        不拿旧框硬套——错误坐标比失败更危险。
        """
        assert self._manual_window is not None  # noqa: S101 - 调用方已判空
        left, top, width, height = self._manual_window
        frame_height, frame_width = int(bgr.shape[0]), int(bgr.shape[1])
        if left + width > frame_width or top + height > frame_height:
            raise MinimapFrameNotFound(
                f"手动小地图窗口 ({left}, {top}) {width}x{height} 超出当前画面 "
                f"{frame_width}x{frame_height}；分辨率可能变了，请重新框选"
            )
        # 手动框的置信度标 1.0 是**用户确认**的意思，不是"视觉上很确定"；
        # source 明确标成 manual，下游可据此区分来源（硬约束 5）。
        roi = MinimapRoi(
            left=left,
            top=top,
            width=width,
            height=height,
            confidence=1.0,
            source=SOURCE_MINIMAP_MANUAL,
        )
        # 手动框 = 整个窗口都是内容区（用户框的就是他要读的区域）。
        lock = MinimapLock(window=roi, content=roi, candidate=None)
        self._last_lock = lock
        return lock

    def _structure_fallback_plausible(self, bgr: np.ndarray, roi: MinimapRoi) -> bool:
        """兜底结果的合理性校验（仅在显式开启 fallback 时生效）。

        登录界面/主视图地形等"不是小地图"的画面必须被拒绝。实测：
        - 小地图内容区：深色占比 0.69，高饱和像素占比约 3.3%（只有少数标记/图标）；
        - 登录界面假框（321x321/518x518/282x282）：深色占比 0.71~0.79（更高！），
          但高饱和像素占比 17%~33%（彩色登录艺术图）——用饱和占比才能分开。
        """
        if roi.left < 0 or roi.top < 0:
            return False
        if roi.right > bgr.shape[1] or roi.bottom > bgr.shape[0]:
            return False
        sub = bgr[roi.top : roi.bottom, roi.left : roi.right]
        if sub.size == 0:
            return False
        gray = cv2.cvtColor(np.ascontiguousarray(sub, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        hsv = _rgb_to_hsv(sub)
        dark_fraction = float((gray <= WHITE_DARK_GRAY_MAX).mean())
        if not (WHITE_MIN_DARK_FRACTION <= dark_fraction <= 0.95):
            return False
        saturated = np.count_nonzero((hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 100))
        return (float(saturated) / float(sub.shape[0] * sub.shape[1])) <= 0.10

    def _build_lock(self, bgr: np.ndarray, candidate: WhiteFrameCandidate) -> MinimapLock:
        """把第一层候选转成 MinimapLock，并按外框比例切出内容区（支持缩放）。"""
        window = MinimapRoi(
            left=candidate.left,
            top=candidate.top,
            width=candidate.width,
            height=candidate.height,
            confidence=_clip01(candidate.score),
            source=SOURCE_MINIMAP_WHITE,
        )
        content = self._content_roi(bgr, candidate)
        return MinimapLock(window=window, content=content, candidate=candidate)

    def _proportional_content_rect(
        self, candidate: WhiteFrameCandidate
    ) -> tuple[int, int, int, int]:
        """按**外框比例**计算内容区矩形（支持小地图缩放）。

        基准来自 canonical 实测：窗口 134x87，内容区 124x85，
        即左右各留 5px、上下各留 1px（比例见 CONTENT_PAD_RATIO_*）。换算后：
        - 134x87  -> pad_x=5、pad_y=1 -> 124x85（与旧实现逐像素一致，零行为变化）
        - 260x168 -> pad_x=10、pad_y=2 -> 240x164（长宽比 1.4634，≈ 真实 1.459）
        """
        pad_x = int(round(candidate.width * CONTENT_PAD_RATIO_X))
        pad_y = int(round(candidate.height * CONTENT_PAD_RATIO_Y))
        return (
            candidate.left + pad_x,
            candidate.top + pad_y,
            candidate.width - 2 * pad_x,
            candidate.height - 2 * pad_y,
        )

    def _content_roi(self, bgr: np.ndarray, candidate: WhiteFrameCandidate) -> MinimapRoi:
        """按比例切出内容区，并用**暗色占比**做缩放无关的校验。

        为什么不再用"固定像素偏移 / 暗色连通域"：
        旧实现用 V∈[40,90] 的暗连通域作内容区。小地图被放大（MINI MAP 的 +/-，
        实测 134x87 -> 260x168，1.94x）后，地图上半部分变亮（V>90），
        暗掩码只覆盖下半条带，最大连通域变成 250x95（长宽比 2.632），
        纵向被切掉约 40% —— 这就是 A 类失败帧的根因。
        比例切割与缩放无关；暗色占比只用于确认"这块看起来确实是地图内容"。
        """
        left, top, width, height = self._proportional_content_rect(candidate)
        if (
            width < 8
            or height < 8
            or left < 0
            or top < 0
            or left + width > bgr.shape[1]
            or top + height > bgr.shape[0]
        ):
            return self._content_roi_by_dark_component(bgr, candidate)
        sub = bgr[top : top + height, left : left + width]
        dark_fraction = 0.0
        if sub.size:
            gray = cv2.cvtColor(np.ascontiguousarray(sub, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            dark_fraction = float((gray <= WHITE_DARK_GRAY_MAX).mean())
        if dark_fraction >= WHITE_MIN_DARK_FRACTION:
            return MinimapRoi(
                left=left,
                top=top,
                width=width,
                height=height,
                confidence=_clip01(candidate.score),
                source=SOURCE_MINIMAP_WHITE,
            )
        # 比例矩形不够暗 -> 试**实测画布带**。
        #
        # 为什么需要这条兜底：新版小地图框内是「标题栏 + 信息面板 + 画布」
        # 三段结构，画布只占下半部分（实测 45/134）。比例切割假设
        # "上下各留 1px"是按老版设计的，在新版上会把标题栏也算进内容区，
        # 导致整块不够暗，从而落到这里。
        #
        # 用实测画布带（第一层逐行算出来的）能精确覆盖真实地图区域。
        # 注意：它排在比例切割**之后**——比例切割对缩放的处理已经过验证，
        # 不能在正常场景下改变既有行为。
        band = self._content_roi_by_canvas_band(candidate, bgr)
        if band is not None:
            return band
        # 再退一步：旧的暗连通域判定。
        return self._content_roi_by_dark_component(bgr, candidate)

    def _content_roi_by_canvas_band(
        self, candidate: WhiteFrameCandidate, bgr: np.ndarray
    ) -> MinimapRoi | None:
        """用第一层算出的**实测深色画布带**构造内容区（新版三段式小地图）。

        返回 None 表示画布带不可用（越界/太小），调用方继续走旧兜底。
        """
        if candidate.canvas_top is None or candidate.canvas_bottom is None:
            return None
        band_top = candidate.canvas_top
        band_height = candidate.canvas_bottom - band_top + 1
        # 优先用剥边框后的**精确左右边界**（canvas_left/right）；
        # 没有时退回"左右各内缩 1px"的保守估计。
        if candidate.canvas_left is not None and candidate.canvas_right is not None:
            band_left = candidate.canvas_left
            band_width = candidate.canvas_right - candidate.canvas_left + 1
        else:
            band_left = candidate.left + 1
            band_width = candidate.width - 2
        if band_height < 8 or band_width < 8:
            return None
        if (
            band_left < 0
            or band_top < 0
            or band_left + band_width > bgr.shape[1]
            or band_top + band_height > bgr.shape[0]
        ):
            return None
        return MinimapRoi(
            left=band_left,
            top=band_top,
            width=band_width,
            height=band_height,
            confidence=_clip01(candidate.score),
            source=SOURCE_MINIMAP_WHITE,
        )

    def _content_roi_by_dark_component(
        self, bgr: np.ndarray, candidate: WhiteFrameCandidate
    ) -> MinimapRoi:
        """旧版内容区判定（暗色连通域），保留为比例校验失败时的兜底。"""
        inner = bgr[
            candidate.top + 1 : candidate.bottom,
            candidate.left + 1 : candidate.right,
        ]
        if inner.size == 0:
            return MinimapRoi(
                left=candidate.left,
                top=candidate.top,
                width=candidate.width,
                height=candidate.height,
                confidence=_clip01(candidate.score),
                source=SOURCE_MINIMAP_WHITE,
            )
        hsv = _rgb_to_hsv(np.ascontiguousarray(inner, dtype=np.uint8))
        dark = (
            (hsv[:, :, 2] >= PANEL_VALUE_LO) & (hsv[:, :, 2] <= PANEL_VALUE_HI)
        ).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(dark, 8)
        best: tuple[int, int, int, int, int] | None = None
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            box_w = int(stats[label, cv2.CC_STAT_WIDTH])
            box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if box_w < 8 or box_h < 8:
                continue
            fill = area / float(box_w * box_h)
            if fill < 0.35:
                continue
            if best is None or area > best[0]:
                best = (
                    area,
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    box_w,
                    box_h,
                )
        if best is None:
            return MinimapRoi(
                left=candidate.left,
                top=candidate.top,
                width=candidate.width,
                height=candidate.height,
                confidence=_clip01(candidate.score),
                source=SOURCE_MINIMAP_WHITE,
            )
        _area, local_left, local_top, box_w, box_h = best
        return MinimapRoi(
            left=candidate.left + 1 + local_left,
            top=candidate.top + 1 + local_top,
            width=box_w,
            height=box_h,
            confidence=_clip01(candidate.score),
            source=SOURCE_MINIMAP_WHITE,
        )

    def _revalidate(self, bgr: np.ndarray, lock: MinimapLock) -> bool:
        """用**当前帧**重新校验上一帧的框是否仍然成立（防止地形变化后沿用错框）。"""
        data = np.ascontiguousarray(bgr, dtype=np.uint8)
        frame_height, frame_width = int(data.shape[0]), int(data.shape[1])
        window = lock.window
        if window.right > frame_width or window.bottom > frame_height:
            return False
        hsv = cv2.cvtColor(data, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 2] >= WHITE_MIN_VALUE) & (hsv[:, :, 1] <= WHITE_MAX_SAT)
        gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)
        top, bottom = window.top, window.bottom - 1
        left, right = window.left, window.right - 1
        edge_fraction = float(
            min(
                white[top, left : right + 1].mean(),
                white[bottom, left : right + 1].mean(),
                white[top : bottom + 1, left].mean(),
                white[top : bottom + 1, right].mean(),
            )
        )
        if edge_fraction < self._min_edge_fraction:
            return False
        inner = gray[top + 1 : bottom, left + 1 : right]
        if inner.size == 0:
            return False
        dark_fraction = float((inner <= WHITE_DARK_GRAY_MAX).mean())
        return dark_fraction >= self._min_dark_fraction

    # ------------------------------------------------------------------ 第二层

    def find_marker(self, frame: Frame, lock: MinimapLock) -> MarkerFix:
        """**第二层**：在内容区里定位角色标记的质心。

        只输出**内容区内相对像素**，不做任何世界坐标换算（第三层的职责）。
        找不到时抛 ``SelfMarkerNotFound``，绝不返回猜的坐标。
        """
        content = lock.content
        try:
            patch = content.crop(frame).data
        except CaptureRoiError as exc:
            raise SelfMarkerNotFound(f"小地图内容区裁剪失败：{exc}") from exc
        candidate = _find_marker_candidate(
            np.ascontiguousarray(patch, dtype=np.uint8),
            min_area=self._min_marker_area,
            min_solidity=self._min_solidity,
        )
        if candidate is None:
            raise SelfMarkerNotFound(
                "小地图内容区内没有满足实心度/色相/面积约束的角色标记"
                f"（{content.width}x{content.height}，最小面积 {self._min_marker_area}，"
                f"最小实心度 {self._min_solidity:.2f}）"
            )
        confidence = _marker_confidence(candidate.area, content.area, candidate.bbox)
        if confidence < self._min_confidence:
            raise SelfMarkerNotFound(
                f"角色标记置信度 {confidence:.3f} 低于阈值 {self._min_confidence}"
            )
        return MarkerFix(
            px=candidate.px,
            py=candidate.py,
            area=candidate.area,
            bbox=candidate.bbox,
            confidence=confidence,
            source=candidate.source,
            content=content,
        )

    def locate(self, frame: Frame) -> MarkerFix:
        """跑完第一层 + 第二层，返回角色标记（不含世界坐标换算）。"""
        lock = self.lock(frame)
        return self.find_marker(frame, lock)

    def __str__(self) -> str:
        return (
            f"MinimapPipeline(min_confidence={self._min_confidence}, "
            f"min_edge_fraction={self._min_edge_fraction}, "
            f"min_marker_area={self._min_marker_area}, "
            f"min_solidity={self._min_solidity})"
        )


def _marker_confidence(area: int, content_area: int, bbox: tuple[int, int, int, int]) -> float:
    """角色标记置信度：面积占比 + 形状规整度（都是无量纲量）。"""
    if content_area <= 0:
        return 0.0
    ratio = float(area) / float(content_area)
    # 实测标记面积 20 / 内容区 10540 ≈ 0.0019；给一个宽区间，中心最优。
    area_score = min(1.0, ratio / 0.002) if ratio <= 0.02 else max(0.0, 1.0 - (ratio - 0.02) / 0.05)
    box_w, box_h = max(1, bbox[2]), max(1, bbox[3])
    aspect = max(box_w, box_h) / min(box_w, box_h)
    shape_score = max(0.0, 1.0 - (aspect - 1.0) / 2.0)
    return _clip01(0.5 * area_score + 0.5 * shape_score)

def _longest_run(flags: np.ndarray) -> int:
    """一维布尔数组中最长的连续 True 长度（纯 numpy，无 Python 循环）。"""
    if flags.size == 0:
        return 0
    padded = np.concatenate(([False], np.asarray(flags, dtype=bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if edges.size == 0:
        return 0
    return int((edges[1::2] - edges[0::2]).max())


def _merge_indices(indices: list[int], gap: int) -> list[list[int]]:
    """把相邻（间隔 <= gap）的索引合并成组，一组代表一条「边」。"""
    if not indices:
        return []
    groups: list[list[int]] = [[indices[0]]]
    for value in indices[1:]:
        if value - groups[-1][-1] <= gap:
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


@dataclass(frozen=True, slots=True)
class WhiteFrameCandidate:
    """第一层白框候选：小地图 UI 窗口的白色边框矩形 + 质量指标。"""

    left: int
    top: int
    width: int
    height: int
    #: 四条边的白像素占比取最小值（1.0 = 四条边全是纯白）。
    edge_fraction: float
    #: 框内深色像素占比（地图内容区应有的样子）。
    dark_fraction: float
    #: 综合评分（越大越可信）。
    score: float
    #: 深色画布带的**绝对**纵坐标（含 top、含 bottom）。
    #: None 表示没找到画布带（理论上不会出现：找到画布带才会成为候选）。
    #:
    #: 为什么需要它：新版小地图框内是「标题栏 + 信息面板 + 画布」三段结构，
    #: 第二层找角色黄点必须**只在这条画布带里找**。若还在整个框内找，
    #: 标题栏的彩色图标和文字会被误判成角色标记。
    canvas_top: int | None = None
    canvas_bottom: int | None = None
    #: 画布带的**绝对**左右边界（含两端）。剥掉描边后的精确范围。
    canvas_left: int | None = None
    canvas_right: int | None = None

    @property
    def right(self) -> int:
        """右边界（不含）。"""
        return self.left + self.width

    @property
    def bottom(self) -> int:
        """下边界（不含）。"""
        return self.top + self.height

    def __str__(self) -> str:
        return (
            f"WhiteFrameCandidate({self.left},{self.top},"
            f"{self.width}x{self.height} edge={self.edge_fraction:.3f} "
            f"dark={self.dark_fraction:.3f} score={self.score:.3f})"
        )


#: 手动小地图窗口的最小边长（像素）。小地图不会比这更小，填错要立刻报错。
MIN_MANUAL_WINDOW_SIDE: Final[int] = 20


def _refine_pure_dark_client_rect(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    light_mean: float = 200.0,
    max_scan_y: int = 12,
    max_scan_x: int = 12,
    sustain: int = 2,
) -> tuple[int, int, int, int]:
    r"""沿四边向内扫描，剥离 1~3px 灰白描边，收敛到真正的深色画布。

    来源
    ====

    移植自 AI3 `player_localization_standalone_withguide/src/vision/tracker.py`
    的 `_refine_pure_dark_client_rect`（第 448 行）。原版是 BGR，
    这里只接受**已经转好的灰度图**，因此与通道约定无关——这是刻意的设计，
    避免"照抄 AI3 的 BGR 代码"引发通道事故。

    为什么需要它
    ============

    小地图外层常有"金/银边框 + 1~3px 灰色内描边 + 标题分割横线"。
    我们的 `_find_dark_canvas_band` 能定位深色画布，但边界会带上这些描边，
    导致内容区比真实画布大 1~3px。别小看这几像素：角色黄点本来就 4~7px，
    边界偏差会直接改变归一化坐标。

    算法
    ====

    1. **先剥上下**：扫顶部/底部若干行，行均值 >= light_mean 即视为浅色描边。
       必须先剥上下——否则左右列均值会被上下整行的浅色像素拉高，
       把本该保留的最左/最右列误判成边框过度切除。
    2. **再剥左右**：只在已剥离的**内部行区间**上计算列均值，避免上下干扰。
    3. 每边最多剥 max_scan_y / max_scan_x 行/列，防止把整张图剥没。

    参数 light_mean=90 与 AI3 一致：实测小地图画布行均值在 60~130，
    而描边行在 190~255，90 能干净分开两者。

    返回新的 (left, top, width, height)，坐标相对传入的 gray。
    """
    x, y, w, h = box
    if gray.size == 0 or w < 4 or h < 4:
        return box
    height, width = gray.shape[:2]
    # 严格裁剪到图内，防止调用方传越界框导致 IndexError。
    x0 = max(0, min(x, width - 1))
    y0 = max(0, min(y, height - 1))
    x1 = max(x0 + 1, min(x + w, width))
    y1 = max(y0 + 1, min(y + h, height))
    sub = gray[y0:y1, x0:x1]
    sh, sw = sub.shape[:2]
    if sh < 4 or sw < 4:
        return box

    def _is_light(values: np.ndarray) -> bool:
        """这一行/列是否算"浅色边框"。"""
        return float(np.mean(values)) >= light_mean

    def _peel_forward(means: np.ndarray, limit: int) -> int:
        """从外向内剥，返回第一处**持续暗**的偏移量。

        为什么要求"持续暗"而不是"第一次变暗就停"：
        实测该客户端边框是「白(255) 暗缝(113) 白(255) 白(255) 白(255)」的结构，
        暗缝后面还有三列纯白描边。若一遇暗就停，会停在暗缝上，
        后面三列白边全被算进画布，内容区右侧/左侧凭空多出 3px。
        要求连续 sustain 条都暗，才能跳过暗缝、越过描边。
        """
        i = 0
        n = len(means)
        while i < limit and i < n:
            if not _is_light(np.array([means[i]])):
                # 检查是否持续暗（含当前这条）。
                run = 0
                j = i
                while j < n and run < sustain:
                    if _is_light(np.array([means[j]])):
                        break
                    run += 1
                    j += 1
                if run >= sustain:
                    return i
            i += 1
        return 0

    scan_y = min(max_scan_y, max(2, sh // 10))
    row_means = [float(np.mean(sub[y, :])) for y in range(sh)]
    top_in = _peel_forward(np.array(row_means), scan_y)
    bot_in = _peel_forward(np.array(row_means[::-1]), scan_y)

    # 上下剥完后剩下的有效行区间；至少保留 5 行，否则左右扫描没有意义。
    row_lo = top_in
    row_hi = max(row_lo + 5, sh - bot_in)
    row_hi = min(row_hi, sh)
    valid = sub[row_lo:row_hi, :]

    scan_x = min(max_scan_x, max(2, sw // 15))
    col_means = [float(np.mean(valid[:, x])) for x in range(sw)]
    left_in = _peel_forward(np.array(col_means), scan_x)
    right_in = _peel_forward(np.array(col_means[::-1]), scan_x)

    return (
        x0 + left_in,
        y0 + top_in,
        max(10, sw - left_in - right_in),
        max(10, sh - top_in - bot_in),
    )


def _find_dark_canvas_band(
    inner_gray: np.ndarray,
    *,
    dark_gray_max: int = WHITE_DARK_GRAY_MAX,
    min_band_ratio: float = 0.18,
    min_row_dark: float = 0.25,
    max_gap_rows: int = 3,
) -> tuple[int, int] | None:
    r"""在白色外框内部找**深色地图画布带**，返回 (top, bottom) 相对坐标。

    为什么需要它
    ============

    旧判据要求"整个框内深色占比 >= 0.35"。2026-11-28 真机实测：
    新版小地图框内是**标题栏 + 信息面板 + 画布**三段结构，
    整框深色占比只有 0.288，于是白框被错误丢弃。

    这个函数改为：逐行统计深色像素比例，找出**连续多行都够暗**的那一段。
    它保留了旧判据的核心价值（纯白假框里没有深色带，会被排除），
    同时兼容带标题栏/信息面板的小地图。

    判据（全部无量纲）：
    - 单行深色比例 >= min_row_dark 才算"画布行"；
    - 允许 max_gap_rows 行以内的断裂（地图里有亮的建筑/路面，会把带切断）；
    - 连续画布行总高度 >= 框高 * min_band_ratio；
    - 取最高的那条连续带。

    为什么允许断裂：实测这张地图（新加坡-驳船码头城）画布内部
    y=106..130 很暗（dark 0.97），y=131..145 因为建筑和路面变亮
    （dark 0.34~0.49），y=146..150 又变暗。如果要求严格连续，
    画布会被切成 25px 和 5px 两段，角色标记所在的中间段反而丢失。

    返回 None 表示没有可信画布带（框内是纯白/纯浅色 -> 不是小地图）。
    """
    if inner_gray.size == 0:
        return None
    height = int(inner_gray.shape[0])
    if height < 4:
        return None
    row_dark = (inner_gray <= dark_gray_max).mean(axis=1)
    is_canvas = row_dark >= min_row_dark

    best: tuple[int, int] | None = None
    best_len = 0
    start = -1
    gap = 0
    for y in range(height):
        if is_canvas[y]:
            if start < 0:
                start = y
            gap = 0
        elif start >= 0:
            gap += 1
            if gap > max_gap_rows:
                end = y - gap
                length = end - start + 1
                if length > best_len:
                    best_len = length
                    best = (start, end)
                start = -1
                gap = 0
    if start >= 0:
        end = height - 1 - gap
        length = end - start + 1
        if length > best_len:
            best_len = length
            best = (start, end)

    if best is None:
        return None
    if best_len < max(4, int(height * min_band_ratio)):
        return None
    return best


def find_white_frame(
    bgr: np.ndarray,
    *,
    search_ratio: float = WHITE_SEARCH_RATIO,
    white_min_value: int = WHITE_MIN_VALUE,
    white_max_sat: int = WHITE_MAX_SAT,
    min_h_run: int = WHITE_MIN_H_RUN,
    min_v_run: int = WHITE_MIN_V_RUN,
    merge_gap: int = WHITE_LINE_MERGE_GAP,
    min_edge_fraction: float = WHITE_MIN_EDGE_FRACTION,
    min_dark_fraction: float = WHITE_MIN_DARK_FRACTION,
    dark_gray_max: int = WHITE_DARK_GRAY_MAX,
    min_side: int = WHITE_MIN_SIDE,
    max_side: int = WHITE_MAX_SIDE,
    max_aspect: float = WHITE_MAX_ASPECT,
) -> WhiteFrameCandidate | None:
    """**第一层**：用白色 UI 边框锁定小地图窗口 BBox。

    为什么这一层取代梯度检测：实测 YOUR_CLIENT_TITLE 的小地图是一个**纯白圆角窗口**
    （边框像素 S=0、V=255，外侧紧邻像素 V=0），对比度是整帧最强的结构性特征。
    而梯度环匹配会被主视图的大面积雪白地形骗走（实测把 124x85 的小地图
    报成盖在静态地形上的 203x203）。

    算法（全部无量纲，无绝对 BGR 常量）：

    1. 只在**左上象限**搜索（小地图固定在左上，实测中心 (79,106)）；
    2. 纯白掩码：V >= white_min_value 且 S <= white_max_sat；
    3. 找出「长白横线」与「长白竖线」：整行/整列的连续白 run 达到长度门槛；
    4. 相邻白线合并成一条边（双层边框会给出相邻两三条线）；
    5. 枚举 上/下 x 左/右 的边组合，逐条校验：
       四边白像素占比 >= min_edge_fraction、框内深色占比 >= min_dark_fraction、
       边长与长宽比在合理区间；
    6. 按 edge_fraction * min(1, dark/0.5) 打分取最优。

    返回 None 表示这一层没有可信结果——**绝不返回「差不多」的框**，
    由上层决定是否用上一帧的框做校验。

    实测：真实客户端 8/8 帧稳定命中 (12,62) 134x87，
    四条边白占比 0.985~1.000，框内深色占比 0.645。
    """
    data = np.ascontiguousarray(bgr, dtype=np.uint8)
    frame_height, frame_width = int(data.shape[0]), int(data.shape[1])
    if frame_height < 16 or frame_width < 16:
        return None

    hsv = cv2.cvtColor(data, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] >= white_min_value) & (hsv[:, :, 1] <= white_max_sat)
    gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)

    # 只搜左上象限。
    limit_h = max(1, min(frame_height, int(frame_height * search_ratio)))
    limit_w = max(1, min(frame_width, int(frame_width * search_ratio)))
    quadrant = white[:limit_h, :limit_w]

    # 长白横线 / 长白竖线。
    # 每一行的最长白 run 长度（用于后续"组内择优"）。
    row_runs = {y: _longest_run(quadrant[y]) for y in range(limit_h)}
    col_runs = {x: _longest_run(quadrant[:, x]) for x in range(limit_w)}
    row_index = [y for y in range(limit_h) if row_runs[y] >= min_h_run]
    col_index = [x for x in range(limit_w) if col_runs[x] >= min_v_run]
    row_groups = _merge_indices(row_index, merge_gap)
    col_groups = _merge_indices(col_index, merge_gap)

    # **组内择优：取组里 run 最长的那一条，而不是组首/组尾。**
    #
    # 2026-11-29 真机事故：小地图上方是**白云天空**时，云的白色同样满足
    # 纯白掩码（V>=245, S<=30），在 y=0~7 形成 138~147px 的"白横线"。
    # merge_gap=4 把它们与真正的边框 y=9 合并成一组 [0..26]，
    # 于是 top 被取成 0，框高算错，候选全部被 min_side/aspect 否决，
    # 最终报"找不到小地图白框"——而画面里小地图明明清清楚楚。
    #
    # 实测两者的区分特征非常干净：
    #     y=0..7   白云   run=138~147
    #     y=9      真边框 run=214   <- 最长
    #     y=13     真边框 run=210
    # 所以"组内取 run 最长者"就能稳定命中真边框。
    # 竖边同理：x=9 的 run=140，明显高于白云区的 40~72。
    # **组内不再预选一条，而是保留全部候选，交给后面的评分决定。**
    #
    # 为什么不能"组内取 run 最长"（我第一版就是这么写的，被合成测试打回）：
    # 白云若**整行铺满**，它的 run 会比真边框更长（1280 vs 214），
    # 于是"最长"反而选中白云行，top=0，框高从 133 变成 142。
    # 真机截图里云是零散的（run 138~147），最长法侥幸有效；
    # 但换个天气/地图就会失效——这是"靠巧合工作"，不能留。
    #
    # 正确做法：枚举所有组合，用**框的结构性证据**评分：
    #   - 四边白占比（白云行无法同时满足左右两条竖边）；
    #   - 框内存在深色画布带（白云框内部没有画布）；
    #   - 面积/长宽比。
    # 白云行组成的"框"因为内部没有画布带，会被直接淘汰。
    # 每组只保留 run 最长的前 N 条作为候选。
    #
    # 为什么要限数量：白云组可能有 20+ 条连续行，若与列组做笛卡尔积，
    # 组合数是 O(行组^2 x 列组^2)，实测直接跑到超时。
    # 取每组 run 最长的前 3 条既能覆盖真边框（通常就是最长那条），
    # 又能让白云行参与竞争（整行铺满时它最长，但会因框内无画布被淘汰）。
    # **每条边只收敛成一个位置：组内 run 最长的那些行/列的"外侧端点"。**
    #
    # ========= 2026-11-29 真机事故与四次试错的完整记录 =========
    #
    # 【事故】小地图上方是白云天空时报"找不到小地图白框"，
    # 而 --dry-run 在另一张图（建筑背景）上正常——看起来像两条路径
    # 不一致，实际是**换了地图**，白云骗过了白框检测。
    #
    # 【根因】白云同样满足纯白掩码，在 y=0~7 形成白横线，
    # _merge_indices(gap=4) 把它与真边框 y=9 合并成一组 [0..26]，
    # 于是取组首得到 top=0，框高算错，候选全被 min_side/aspect 否决。
    #
    # 【我试错四次，全部失败，记录在此避免后人重蹈】
    #   1. 组内取 run 最长 -> 真机有效（边框 214 > 白云 147），
    #      但合成整片天空时云铺满整行（1280 > 220），反而选中云。
    #   2. 候选全交给评分 -> 评分偏好内层描边（深色占比略高），
    #      canonical 框宽 134 被算成 130。
    #   3. 取组首+组尾 -> 组首可能是内层，canonical 又错。
    #   4. 并列取组尾 -> 合成帧列组 [20..24] 全并列，框宽 134 变 130。
    #
    # 【最终判据，由四组实测数据交叉验证】
    #   真 UI 边框是**有界且完整**的一条线，因此同时满足两条：
    #     (a) **不触画面边缘**——云/雪/白墙是无界自然景物，
    #         会一直铺到画面边缘；UI 边框则是有界矩形。
    #     (b) **run 长度接近组内最长者**——真边框横贯整个框，
    #         而框内零碎白色（文字、图标、装饰线）都短得多。
    #   过滤后取组首（用于上/左边）与组尾（用于下/右边），
    #   即**最外侧端点**，这正是原始语义，也是 UI 边框的真实外沿。
    #
    #   四组数据验证：
    #     canonical 列组 [12,14,15,16] run=[120,88,87,87]
    #        -> (a) 都不触边；(b) 0.8*120=96，只剩 12 -> 左=12
    #        右组 [141,142,143,145] run=[87,87,88,120] -> 只剩 145
    #        => 框宽 145-12+1 = 134  OK（期望 134）
    #     scaled 行组 [201,202] run=[256,256] -> 都留，取组尾 202
    #        => 框高 202-35+1 = 168  OK（期望 168）
    #     synthetic 列组 [20..24] run 全 87 -> 都留，取组首 20 / 组尾 153
    #        => 框宽 153-20+1 = 134  OK（期望 134）
    #     NOW.png 行组 [0..26]：白云 0~7 run=138~147，边框 y=9 run=214
    #        -> (b) 0.8*214=171，只剩 9/13/26 -> 取组首 9
    #        => top=9  OK（修复前是 0）
    #   合成整片天空时白云 run=1280 触边，被 (a) 直接剔除。
    def _touches_frame_edge(run_length: int, axis_size: int) -> bool:
        """白线几乎铺满整个搜索象限 -> 是无界背景（云/雪/白墙）。"""
        return run_length >= axis_size * 0.97

    def _pick_edge(
        group: list[int], runs: dict[int, int], axis_size: int
    ) -> list[int]:
        """把一个合并组收敛成**一个**位置（组内最外侧的可信端点）。"""
        filtered = [
            v for v in group if not _touches_frame_edge(runs[v], axis_size)
        ]
        if not filtered:
            # 整组都被判为触边：这是无界背景，整组丢弃。
            return []
        # 只保留 run 接近组内最长者的行/列（真边框横贯整框）。
        best_run = max(runs[v] for v in filtered)
        solid = [v for v in filtered if runs[v] >= best_run * 0.8]
        # 组首 = 最外侧（用于 top/left），组尾 = 最外侧（用于 bottom/right）。
        return [solid[0], solid[-1]] if len(solid) > 1 else solid

    row_edges = [_pick_edge(group, row_runs, limit_w) for group in row_groups]
    col_edges = [_pick_edge(group, col_runs, limit_h) for group in col_groups]
    # 丢弃空组（无界背景整组被剔除后会出现）。
    row_edges = [group for group in row_edges if group]
    col_edges = [group for group in col_edges if group]
    # 过滤后可能整组为空，去掉空组。
    row_edges = [group for group in row_edges if group]
    col_edges = [group for group in col_edges if group]
    if len(row_edges) < 2 or len(col_edges) < 2:
        return None

    best: WhiteFrameCandidate | None = None
    for upper in range(len(row_edges)):
        for lower in range(upper + 1, len(row_edges)):
          # _pick_candidates 已经决定了每组的候选（小组=边界，大组=3 个），
          # 这里直接逐条尝试即可。
          for top in row_edges[upper]:
           for bottom in row_edges[lower]:
            height = bottom - top + 1
            if not min_side <= height <= max_side:
                continue
            for leftmost in range(len(col_edges)):
                for rightmost in range(leftmost + 1, len(col_edges)):
                  for left in col_edges[leftmost]:
                   for right in col_edges[rightmost]:
                    width = right - left + 1
                    if not min_side <= width <= max_side:
                        continue
                    if bottom >= limit_h or right >= limit_w:
                        continue
                    aspect = max(width, height) / min(width, height)
                    if aspect > max_aspect:
                        continue
                    # 四边白像素占比（取最弱的一条边）。
                    edge_fraction = float(
                        min(
                            white[top, left : right + 1].mean(),
                            white[bottom, left : right + 1].mean(),
                            white[top : bottom + 1, left].mean(),
                            white[top : bottom + 1, right].mean(),
                        )
                    )
                    if edge_fraction < min_edge_fraction:
                        continue
                    # 框内必须**含有**深色地图画布（不是"整框都是深色"）。
                    #
                    # 2026-11-28 真机实测推翻了这个前提：
                    # 新版小地图的框内是这样的（总高 146px）：
                    #     y=40..55   白色标题栏 "MINI MAP"   mean=209  dark=0.08
                    #     y=56..96   米色信息面板（地图名/图标）mean=176  dark=0.08
                    #     y=106..166 深色地图画布            mean=106  dark=0.61
                    #     y=170..179 浅色下边框              mean=195  dark=0.00
                    # 整框深色占比只有 0.288，低于旧阈值 0.35，于是**白框明明
                    # 找到了却被丢弃**，最终报"找不到小地图白框"——
                    # 错误信息把人引向了完全错误的方向（去调白框阈值）。
                    #
                    # 正确判据：框内**存在**一条足够大的深色画布带。
                    # 这既保留了"排除白底假框"的能力（纯白框内没有深色带），
                    # 又兼容新版带标题栏/信息面板的小地图。
                    inner = gray[top + 1 : bottom, left + 1 : right]
                    if inner.size == 0:
                        continue
                    dark_fraction = float((inner <= dark_gray_max).mean())
                    canvas = _find_dark_canvas_band(
                        inner, dark_gray_max=dark_gray_max
                    )
                    if canvas is None:
                        continue
                    canvas_top, canvas_bottom = canvas
                    if dark_fraction < min_dark_fraction and canvas is None:
                        continue
                    # **剥掉画布带自身的 1~3px 灰白描边**（移植自 AI3
                    # `_refine_pure_dark_client_rect`）。
                    #
                    # 画布带是按"行足够暗"切出来的，但小地图画布四周常有
                    # 一圈灰色内描边、底部还有一条浅色分割线。实测该客户端
                    # 画布带 (9,80,220,45) 的四列均值为 255（纯白描边），
                    # 剥完后变成 (14,80,203,41) —— 左右各让开 5px 白边，
                    # 底部让开 4px 浅色分割线。
                    #
                    # 这几像素很关键：角色黄点本身只有 4~7px，
                    # 边界多算 5px 会让归一化坐标产生系统性偏移。
                    # **只在真的检测到描边时才剥**（否则保持既有行为）。
                    #
                    # 2026-11-29 回归：合成测试帧的画布边缘直接就是深色，
                    # 没有灰白描边。但剥边框按"内缩扫描"逻辑仍会剥掉
                    # 左右各 5px（它把画布最外侧的暗列也算作"边界"），
                    # 导致内容区宽从 240 变成 250，6 个合成帧测试失败。
                    #
                    # 判据：只有**最外层确实是浅色**时才剥。
                    # 真机小地图画布外圈是纯白描边（列均值 255），需要剥；
                    # 合成帧外圈直接是深色画布（列均值 78），不该剥。
                    band_box = (left, top + 1 + canvas_top, width, canvas_bottom - canvas_top + 1)
                    _bx, _by, _bw, _bh = band_box
                    _outer_light = max(
                        float(np.mean(gray[_by, _bx : _bx + _bw])),
                        float(np.mean(gray[_by + _bh - 1, _bx : _bx + _bw])),
                        float(np.mean(gray[_by : _by + _bh, _bx])),
                        float(np.mean(gray[_by : _by + _bh, _bx + _bw - 1])),
                    )
                    if _outer_light >= 200.0:
                        band_box = _refine_pure_dark_client_rect(gray, band_box)
                    ref_left, ref_top, ref_w, ref_h = band_box
                    # **评分：白边完整性为主，画布带面积为辅。**
                    #
                    # 2026-11-29 真机：白云把 y=0~7 与真边框 y=9 合并成一组后，
                    # 出现 top=9 与 top=13 两个都"合法"的候选。
                    #
                    # 我试错了三次，每次都偏向错误的 top=13：
                    #   1. edge x min(1, dark/0.5)   -> 13 胜（df 高 0.01 压过 ef 高 0.009）
                    #   2. 再乘 band_ratio            -> 13 胜（框更矮，比例反而更高）
                    #   3. 再乘 band_area             -> 13 胜（面积差不足以翻转）
                    #
                    # 三次都失败，说明 `min(1.0, dark/0.5)` 这个**饱和归一化**是元凶：
                    # df 在 0.31~0.33 区间时被放大 2 倍，0.01 的差异变成 0.02，
                    # 足以压过 ef 的真实优势（0.9727 vs 0.9636）。
                    #
                    # 正确做法：**ef 优先**。真边框是完整连续的一整条白线，
                    # ef 天然最高（0.9727 vs 0.9636）；df 只作为"框内有画布"的
                    # 定性门槛（已在上面 canvas is None 处判过），不再参与精算。
                    # 画布带面积作为同 ef 时的次级判据。
                    band_area = (canvas_bottom - canvas_top + 1) * max(1, width - 2)
                    score = edge_fraction * 1000.0 + float(band_area) / 1000.0
                    candidate = WhiteFrameCandidate(
                        left=left,
                        top=top,
                        width=width,
                        height=height,
                        edge_fraction=edge_fraction,
                        dark_fraction=dark_fraction,
                        score=score,
                        canvas_top=ref_top,
                        canvas_bottom=ref_top + ref_h - 1,
                        canvas_left=ref_left,
                        canvas_right=ref_left + ref_w - 1,
                    )
                    # 评分并列时取**更外侧**的框（top 更小、bottom 更大）。
                    #
                    # 2026-11-29：scaled 夹具的底边组 [201,202] 两条 run 相同，
                    # ef 也完全相同（0.9769），谁先遍历到谁赢 -> 取到 201，
                    # 框高 167（期望 168），内容区跟着差 1px。
                    #
                    # UI 边框的外沿才是真边界，所以并列时必须选外沿：
                    # 上/左取更小值，下/右取更大值（即面积更大者）。
                    if best is None or candidate.score > best.score:
                        best = candidate
                    elif candidate.score == best.score and (
                        candidate.height * candidate.width
                        > best.height * best.width
                    ):
                        best = candidate
    return best


def _marker_mask_multi_hue(patch: np.ndarray) -> np.ndarray:
    """**第二层**：在小地图内容区里取「角色标记」掩码（真实黄色优先、真实青色兜底）。

    实测真实颜色：角色是**黄色实心块**（RGB≈(238,234,4)，RGB2HSV 下 H≈29.4、
    S≈250、V≈238）；传送门是**青色空心环**（RGB≈(54,180,221)，H≈97）。
    早期误按 BGR 解释，才把两者叫反。这里同时兼容两个色相区间，但
    **每个区间独立成一个掩码通道**，上层按权重（黄色=角色 1.0 > 青色=传送门 0.9）
    排序，而不是被面积更大的干扰物（传送门空心环 area=36 > 角色 20）抢走。
    """
    hsv = _rgb_to_hsv(patch)
    masks: list[np.ndarray] = []
    for hue_lo, hue_hi, sat_lo, value_lo, _weight in MARKER_HUE_RANGES:
        lower = np.array([hue_lo, sat_lo, value_lo], dtype=np.uint8)
        upper = np.array([hue_hi, 255, 255], dtype=np.uint8)
        masks.append(cv2.inRange(hsv, lower, upper))
    return masks


def _six_dim_dot_score(
    blob: np.ndarray,
    component_bgr: np.ndarray,
    component_hsv: np.ndarray,
    area: int,
    box_w: int,
    box_h: int,
    *,
    extracted: bool = False,
) -> float:
    r"""六维评分模型：区分真黄点与黄色文字/平台线。

    来源
    ====

    移植自 AI3 `player_localization_standalone_withguide/src/vision/tracker.py`
    第 1369 行的 `dot_score`。原版权重完全保留，只把颜色通道访问改成
    我们的 RGB 约定（原版注释里的 BGR 在这里是 RGB）。

    为什么现有 `area / aspect` 不够
    ================================

    面积大 + 长宽比接近 1 的东西很多：黄色招牌、黄色平台线的一段、
    地图上的黄色路灯光晕。它们都能通过"面积+长宽比"筛选，
    然后在角色靠近时抢走标记。

    真正的角色黄点有六个物理特征，缺一不可：

    1. **CoreRatio**：高饱和核心占比。黄点核心 S>=235，抗锯齿边缘则不是。
    2. **ChannelSTD**：三通道标准差。纯色点内部颜色高度一致，文字/纹理不一致。
    3. **AreaFit**：面积贴合 22px 理想值（实测黄点 4x4~7x7）。
    4. **SquareFit**：接近正方形。
    5. **DensityFit**：填充密度贴合 0.64（圆点在方框内的理论占比 pi/4）。
    6. **Symmetry**：翻转对称性。黄点天然左右/上下对称；
       平台线这类细长条翻转后重合度极低——这是区分"粘连"的关键维度。

    权重（与 AI3 一致）：

        S = 1.35*CoreRatio + 1.00*(1-STD/28) + 0.55*AreaFit
          + 0.35*SquareFit + 0.45*DensityFit + 0.55*Symmetry

    `extracted=True` 表示这是从粘连大块里切出来的窗口，
    扣 0.08 分——完整组件优先，避免切窗口反而抢走完整候选。
    """
    if area <= 0 or box_w <= 0 or box_h <= 0:
        return 0.0
    if component_bgr.size == 0 or component_hsv.size == 0:
        return 0.0

    density = area / float(box_w * box_h)
    # 1. 高饱和核心占比。
    saturated_core = component_hsv[:, 1] >= 235
    core_ratio = float(np.mean(saturated_core)) if saturated_core.size else 0.0
    # 2. 三通道标准差（RGB，通道顺序不影响标准差）。
    channel_std = float(np.mean(np.std(component_bgr.astype(np.float32), axis=0)))
    # 3. 面积贴合理想值 22px。
    area_fit = max(0.0, 1.0 - abs(float(area) - 22.0) / 22.0)
    # 4. 正方形贴合。
    square_fit = 1.0 - abs(float(box_w - box_h)) / max(1.0, float(max(box_w, box_h)))
    # 5. 密度贴合 pi/4。
    density_fit = max(0.0, 1.0 - abs(density - 0.64) / 0.50)
    # 6. 翻转对称性。
    sym_lr = 1.0 - float(np.mean(blob != np.fliplr(blob)))
    sym_ud = 1.0 - float(np.mean(blob != np.flipud(blob)))
    symmetry = max(0.0, (sym_lr + sym_ud) * 0.5)

    score = (
        1.35 * min(1.0, core_ratio / 0.55)
        + 1.00 * max(0.0, 1.0 - channel_std / 28.0)
        + 0.55 * area_fit
        + 0.35 * square_fit
        + 0.45 * density_fit
        + 0.55 * symmetry
    )
    if extracted:
        score -= 0.08
    return float(score)


def _component_solidity(blob: np.ndarray) -> float:
    """Solidity = 前景像素数 / 凸包填充像素数（口径 1，唯一推荐口径）。

    为什么不用另外两种口径作分母：
    - polygon 面积（cv2.contourArea）是亚像素量，对 6x6 这种小标记会小于像素数，
      比值可能 >1（实测实心 1.176、空心 0.878，阈值 0.8 无法区分）；
    - bbox 填充率只是矩形占比（实测实心 0.556、空心 0.562，反而空心更大）。
    凸包像素数用 cv2.convexHull + drawContours 填充后 np.count_nonzero 计数，
    与审核阶段实测的 0.8333 / 0.6923 口径完全一致。
    """
    area = int(np.count_nonzero(blob))
    if area <= 0:
        return 0.0
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    hull_mask = np.zeros_like(blob, dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 1, -1)
    hull_pixels = int(np.count_nonzero(hull_mask))
    return (float(area) / float(hull_pixels)) if hull_pixels > 0 else 0.0


@dataclass(frozen=True, slots=True)
class MarkerCandidate:
    """第二层候选：已通过实心度过滤，并带"选择来源"（实心度 / 色相）。"""

    px: float
    py: float
    area: int
    bbox: tuple[int, int, int, int]
    solidity: float
    hue_priority: int
    source: str


def _find_marker_candidate(
    patch: np.ndarray,
    *,
    min_area: int = DEFAULT_MIN_MARKER_AREA,
    max_area_ratio: float = 0.06,
    max_aspect: float = 3.0,
    min_solidity: float = DEFAULT_MIN_SOLIDITY,
) -> MarkerCandidate | None:
    """实心度主判据 + 色相辅助的候选选择（find_marker_centroid 的详细版）。

    判定顺序（本轮升级后的硬规则）：

    1. **实心度过滤**：每个连通域计算 Solidity = 前景像素 / 凸包像素；
       Solidity < min_solidity（默认 0.8）直接剔除 —— 空心环（传送门）出局。
    2. **色相优先级**：只剩实心候选后，真实黄色（角色）= 优先级 1、
       真实青色（传送门）= 优先级 2；优先级小者胜。
    3. **同色相内平局**：按 score = area / aspect 取最大（沿用既有规则），
       即同一色相里面积更大、形状更方正者优先。

    为什么必须把实心度升为主判据：仅凭色相优先级时，一旦角色/传送门颜色对调，
    黄色空心环会被优先选中（上一轮 S2 反例已证实）。实心度与颜色无关，
    才是区分"角色实心块 / 传送门空心环"的稳定判据。
    """
    data = np.ascontiguousarray(patch, dtype=np.uint8)
    if data.ndim != 3 or data.shape[2] != 3:
        return None
    height, width = int(data.shape[0]), int(data.shape[1])
    if height < 4 or width < 4:
        return None

    masks = _marker_mask_multi_hue(data)
    patch_area = height * width
    area_lo = max(int(min_area), int(patch_area * 0.00005))
    area_hi = max(area_lo + 1, int(patch_area * max_area_ratio))

    survivors: list[MarkerCandidate] = []
    for priority, (mask, _rng) in enumerate(zip(masks, MARKER_HUE_RANGES, strict=True), start=1):
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        best: tuple[float, float, float, int, tuple[int, int, int, int], float] | None = None
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < area_lo or area > area_hi:
                continue
            box_w = int(stats[label, cv2.CC_STAT_WIDTH])
            box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if box_w <= 0 or box_h <= 0:
                continue
            aspect = max(box_w, box_h) / min(box_w, box_h)
            if aspect > max_aspect:
                continue
            blob = (labels == label).astype(np.uint8)
            solidity = _component_solidity(blob)
            if solidity < min_solidity:
                continue
            # 六维评分（移植自 AI3），取代原来过于简单的 area/aspect。
            bbox_l = int(stats[label, cv2.CC_STAT_LEFT])
            bbox_t = int(stats[label, cv2.CC_STAT_TOP])
            # blob 是**整张 patch** 尺寸的掩码，必须先裁到 bbox 范围，
            # 否则布尔索引会因尺寸不匹配而抛 IndexError。
            blob_crop = blob[bbox_t : bbox_t + box_h, bbox_l : bbox_l + box_w].astype(bool)
            sub_rgb = data[bbox_t : bbox_t + box_h, bbox_l : bbox_l + box_w]
            comp_rgb = sub_rgb[blob_crop]
            comp_hsv = _rgb_to_hsv(
                np.ascontiguousarray(sub_rgb, dtype=np.uint8)
            )[blob_crop]
            score = _six_dim_dot_score(
                blob_crop, comp_rgb, comp_hsv, area, box_w, box_h
            )
            if best is None or score > best[0]:
                bbox = (
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    box_w,
                    box_h,
                )
                best = (
                    score,
                    float(centroids[label][0]),
                    float(centroids[label][1]),
                    area,
                    bbox,
                    solidity,
                )

            # **粘连滑动窗口切割**（移植自 AI3 第 1393 行）。
            #
            # 场景：角色站在同色黄色平台线上时，黄点与平台线融合成
            # 一个 20x6 之类的超长连通域。它尺寸超标、长宽比也不合格，
            # 于是**整个被丢掉**，标记直接消失。
            #
            # 做法：在这个大块内部用标准窗口（4x4~7x7）滑一遍，
            # 每个窗口独立参与六维评分。真黄点那一小块对称性好、
            # 密度接近 pi/4，会自然胜出；平台线切出来的窗口对称性差。
            #
            # 限制条件（与 AI3 一致）：只对面积 5~120、宽<=24、高<=16
            # 的块做切割，避免在整张黄色地图纹理上穷举。
            # 只在**明显粘连**时才切割。
            #
            # 判据不是"尺寸超标"，而是"长宽比失衡"：
            # 粘连的本质是黄点与**细长的平台线**融合，必然造成长宽比
            # 明显偏离 1（如 24x6、20x5）。
            #
            # 实测反例：合成测试里 9x9 的方块（面积 49）尺寸超标但
            # 长宽比恰好是 1.0，它是**完整的正方形黄点**。若按"尺寸超标"
            # 就切割，会从完整方块里切出偏移的 5x5 窗口，
            # 质心从 (30,20) 漂到 (30,18.38)，四个测试立刻失败。
            # 真正的黄点本来就可能是 9x9（放大后），不能因为"大"就切。
            is_sticky = (
                max(box_w, box_h) / max(1, min(box_w, box_h)) > 1.6
            )
            if (
                is_sticky
                and 5 <= area <= 120
                and box_w <= 24
                and box_h <= 16
            ):
                for cw in range(MIN_DOT_SIDE, MAX_DOT_SIDE + 1):
                    for ch in range(MIN_DOT_SIDE, MAX_DOT_SIDE + 1):
                        if cw > box_w or ch > box_h:
                            continue
                        for oy in range(0, int(box_h - ch + 1)):
                            for ox in range(0, int(box_w - cw + 1)):
                                win = blob_crop[oy : oy + ch, ox : ox + cw]
                                win_area = int(np.count_nonzero(win))
                                if win_area < 5:
                                    continue
                                win_density = win_area / float(cw * ch)
                                if win_density < 0.28:
                                    continue
                                win_rgb = sub_rgb[oy : oy + ch, ox : ox + cw][win]
                                win_hsv = _rgb_to_hsv(
                                    np.ascontiguousarray(
                                        sub_rgb[oy : oy + ch, ox : ox + cw],
                                        dtype=np.uint8,
                                    )
                                )[win]
                                if win_rgb.size == 0:
                                    continue
                                win_score = _six_dim_dot_score(
                                    win, win_rgb, win_hsv,
                                    win_area, cw, ch, extracted=True,
                                )
                                if best is None or win_score > best[0]:
                                    ys_w, xs_w = np.nonzero(win)
                                    best = (
                                        win_score,
                                        float(bbox_l + ox + np.mean(xs_w)),
                                        float(bbox_t + oy + np.mean(ys_w)),
                                        win_area,
                                        (bbox_l + ox, bbox_t + oy, cw, ch),
                                        1.0,
                                    )
        if best is not None:
            _score, px, py, area, bbox, solidity = best
            survivors.append(
                MarkerCandidate(
                    px=px,
                    py=py,
                    area=area,
                    bbox=bbox,
                    solidity=solidity,
                    hue_priority=priority,
                    source=SOURCE_SELF_MARKER_SOLID,
                )
            )

    if not survivors:
        return None
    # 实心度已经过滤完；这里只剩"色相优先级"决定（同优先级内已按 score 取最优）。
    survivors.sort(key=lambda candidate: candidate.hue_priority)
    chosen = survivors[0]
    # 来源：只有单一色相通道留下实心候选 -> 实心度直接决定；
    #       多个色相通道都有实心候选 -> 由色相优先级打破平局（"色相辅助"）。
    source = SOURCE_SELF_MARKER_SOLID if len(survivors) == 1 else SOURCE_SELF_MARKER_HUE
    return MarkerCandidate(
        px=chosen.px,
        py=chosen.py,
        area=chosen.area,
        bbox=chosen.bbox,
        solidity=chosen.solidity,
        hue_priority=chosen.hue_priority,
        source=source,
    )


def find_marker_centroid(
    patch: np.ndarray,
    *,
    min_area: int = DEFAULT_MIN_MARKER_AREA,
    max_area_ratio: float = 0.06,
    max_aspect: float = 3.0,
    min_solidity: float = DEFAULT_MIN_SOLIDITY,
) -> tuple[float, float, int, tuple[int, int, int, int]] | None:
    """**第二层**：在小地图内容区里找角色标记，返回**质心**像素坐标。

    判定顺序（实心度主判据 + 色相辅助）：
    1. 实心度过滤：Solidity = 前景像素 / 凸包像素，< min_solidity（默认 0.8）剔除；
    2. 色相优先级：真实黄色（角色）> 真实青色（传送门）；
    3. 同色相内按 score = area / aspect 取最大。

    为什么用质心而不是外接框中心：标记可能是不规则形状或被边缘裁切，
    外接框中心会被这些因素拉偏；连通域的质心是像素分布的真实中心。

    面积下限 DEFAULT_MIN_MARKER_AREA（默认 12）用来排除地上的小色斑。

    返回 (px, py, area, (bbox_left, bbox_top, bbox_w, bbox_h))，
    坐标是**小地图内容区内的相对像素**；找不到时返回 None。
    """
    candidate = _find_marker_candidate(
        patch,
        min_area=min_area,
        max_area_ratio=max_area_ratio,
        max_aspect=max_aspect,
        min_solidity=min_solidity,
    )
    if candidate is None:
        return None
    return (candidate.px, candidate.py, candidate.area, candidate.bbox)

def _find_dark_panel(bgr: np.ndarray) -> tuple[MinimapRoi, float] | None:
    """用"暗色内容区"直接框出小地图面板，返回 (roi, prior)。

    这是针对实测客户端的**强先验**：小地图内容区是一块低饱和、中低亮度的
    暗色矩形，四周被纯白面板边框包住。实测该掩码在整帧内只命中唯一一个
    连通域 (17,63,124x85)，8 帧完全稳定。

    相比"梯度环模板匹配"，这条路径不会被主视图里大面积雪白地形/棕色山脉
    的强梯度骗走——实测旧路径把 518x518 的雪山误报成小地图，是"坐标卡死"
    的真正根因。

    找不到或证据不足时返回 None，交回既有的梯度/直线候选（绝不猜）。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    mask = (
        (sat <= PANEL_SAT_MAX) & (val >= PANEL_VALUE_LO) & (val <= PANEL_VALUE_HI)
    ).astype(np.uint8)
    if not mask.any():
        return None

    frame_area = float(bgr.shape[0] * bgr.shape[1])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[float, MinimapRoi] | None = None
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < frame_area * PANEL_MIN_AREA_RATIO:
            continue
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        if width <= 0 or height <= 0:
            continue
        fill = float(area) / float(width * height)
        if fill < PANEL_MIN_FILL:
            continue
        aspect = max(width, height) / min(width, height)
        if aspect > PANEL_MAX_ASPECT:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])

        # 交叉确认：面板内部必须真的有小地图标记（角色 + 传送门/NPC）。
        # 单靠"暗色块"会把主视图里的暗色地形也框进来，这一步把两者分开。
        inner_hsv = hsv[top : top + height, left : left + width]
        inner_markers = int(
            np.count_nonzero((inner_hsv[:, :, 1] >= 100) & (inner_hsv[:, :, 2] >= 100))
        )
        if inner_markers < PANEL_MIN_MARKERS:
            continue

        prior = min(1.0, fill) * min(1.0, area / (frame_area * 0.02))
        roi = MinimapRoi(
            left=left,
            top=top,
            width=width,
            height=height,
            confidence=0.0,
            source=SOURCE_MINIMAP_PANEL,
        )
        if best is None or prior > best[0]:
            best = (prior, roi)
    return None if best is None else (best[1], best[0])


def _brown_mask(bgr: np.ndarray) -> np.ndarray:
    """A 逆向得到的棕黄掩码：地图底色/背景，用于把黄点从背景里摘出来。"""
    blue = bgr[:, :, 0].astype(np.int16)
    green = bgr[:, :, 1].astype(np.int16)
    red = bgr[:, :, 2].astype(np.int16)
    mask = (
        (red >= BROWN_R_LO)
        & (red <= BROWN_R_HI)
        & (green >= BROWN_G_LO)
        & (green <= BROWN_G_HI)
        & (blue >= BROWN_B_LO)
        & (blue <= BROWN_B_HI)
        & ((red - blue) >= BROWN_RB_LO)
        & ((red - blue) <= BROWN_RB_HI)
    )
    return mask.astype(np.uint8)


def _otsu_floor(values: np.ndarray, *, floor: int, cap: int) -> int:
    """在给定像素集合上跑 Otsu，得到一个自适应亮度下限。"""
    if values.size == 0:
        return int(floor)
    sample = values.reshape(-1, 1).astype(np.uint8)
    threshold, _ = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(min(max(int(threshold), int(floor)), int(cap)))


class SelfMarkerDetector:
    """在小地图 ROI 内找角色标记（真实颜色为**黄色**实心块），输出小地图相对像素坐标。

    **通道语义修正**：`Frame` 契约是 RGB（capture/provider.py:20,74），早期误用
    `COLOR_BGR2HSV` 造成色相镜像，把真实黄色的角色标记叫成了"青色"。本类因此改用
    `COLOR_RGB2HSV`，默认色相区间取 `HUE_YELLOW_*`（真实黄色，实测 H≈29.4、
    S≈250、V≈238）。`HUE_CYAN_*` 现在对应真实青色的传送门（H≈97），
    不再作为默认角色区间。

    **质心 + 面积下限**：命中连通域后取**质心**（connectedComponentsWithStats
    的 centroids）而不是外接框中心——外接框中心会被不规则形状/贴边裁切拉偏；
    同时要求连通域像素数达到 DEFAULT_MIN_MARKER_AREA，避免把地上的小色斑
    当成角色。

    **空间连续性过滤（Spatial Continuity Filter）**：小地图上不止一个高饱和元素
    （传送门环、NPC 高亮都可能命中掩码），逐帧独立取"最大连通块"会在
    两个候选之间横跳（实测在 (836,-728) 与 (690,-675) 间反复，跨度 140+ px），
    再叠加坐标换算就是"角色瞬移"。过滤规则：

    - 当前帧候选距上一帧已确认位置 <= max_jump_px：正常接受。
    - 超过 max_jump_px：只有当本帧置信度比上一帧高出 confidence_gain 以上，
      才认为是"真的移动了/真的换了目标"，否则判定本帧定位不可信并抛
      SelfMarkerNotFound —— **绝不把噪声当成瞬移**。

    抛错而不是"沿用上一帧坐标"：沿用等于用旧数据伪装新观测，会让闭环的
    "按键后重新定位验证"失效（永远看到没动，误判卡住）。上层拿到失败
    就会停下，比鬼畜安全得多。
    """

    def __init__(
        self,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        hue_lo: int = HUE_YELLOW_LO,
        hue_hi: int = HUE_YELLOW_HI,
        sat_lo: int = SAT_YELLOW_LO,
        value_lo: int = VALUE_YELLOW_LO,
        value_cap: int = VALUE_YELLOW_CAP,
        max_area_ratio: float = 0.06,
        min_area: int = DEFAULT_MIN_MARKER_AREA,
        max_jump_px: float = DEFAULT_MAX_JUMP_PX,
        confidence_gain: float = DEFAULT_CONFIDENCE_GAIN,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise SelfLocatorError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        if max_jump_px <= 0.0:
            raise SelfLocatorError(f"max_jump_px 必须为正：{max_jump_px}")
        if not 0.0 <= confidence_gain <= 1.0:
            raise SelfLocatorError(f"confidence_gain 必须落在 [0, 1]：{confidence_gain}")
        if not 0 <= hue_lo < hue_hi <= 180:
            raise SelfLocatorError(f"黄色 H 区间非法：[{hue_lo}, {hue_hi}]")
        if not 0 <= sat_lo <= 255:
            raise SelfLocatorError(f"sat_lo 必须落在 [0, 255]：{sat_lo}")
        if not 0 <= value_lo <= 255 or not value_lo <= value_cap <= 255:
            raise SelfLocatorError(f"亮度区间非法：[{value_lo}, {value_cap}]")
        if not 0.0 < max_area_ratio <= 1.0:
            raise SelfLocatorError(f"max_area_ratio 必须落在 (0, 1]：{max_area_ratio}")
        if min_area < 1:
            raise SelfLocatorError(f"min_area 至少为 1：{min_area}")
        self._min_confidence = float(min_confidence)
        self._hue_lo = int(hue_lo)
        self._hue_hi = int(hue_hi)
        self._sat_lo = int(sat_lo)
        self._value_lo = int(value_lo)
        self._value_cap = int(value_cap)
        self._max_area_ratio = float(max_area_ratio)
        self._min_area = int(min_area)
        self._max_jump_px = float(max_jump_px)
        self._confidence_gain = float(confidence_gain)
        # 上一帧**已确认**的位置与置信度；None 表示还没有历史（首帧不设限）。
        self._last: SelfPosition | None = None

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    @property
    def max_jump_px(self) -> float:
        """允许的帧间最大位移（像素）；超过则要求置信度明显提升。"""
        return self._max_jump_px

    @property
    def last_position(self) -> SelfPosition | None:
        """上一帧已确认的定位结果（供诊断/测试读取）。"""
        return self._last

    def reset_tracking(self) -> None:
        """清空历史（换地图、重新标定、或人工重置后调用）。"""
        self._last = None

    def _apply_continuity_filter(self, position: SelfPosition) -> SelfPosition:
        """空间连续性过滤：拒绝"没有证据的瞬移"。

        首帧无条件接受（还没有可比对的历史）。此后若本帧与上一帧的像素
        距离超过 max_jump_px，必须有 confidence_gain 以上的置信度提升才放行，
        否则抛 SelfMarkerNotFound —— 让上层安全停下，而不是带着噪声乱走。
        """
        last = self._last
        if last is None:
            self._last = position
            return position

        dx = position.minimap_x - last.minimap_x
        dy = position.minimap_y - last.minimap_y
        jump = math.hypot(dx, dy)
        if jump <= self._max_jump_px:
            self._last = position
            return position

        gain = float(position.confidence) - float(last.confidence)
        if gain >= self._confidence_gain:
            LOGGER.info(
                "定位跳变 %.1fpx 但有置信度支撑（%.3f -> %.3f，增益 %.3f），接受",
                jump,
                last.confidence,
                position.confidence,
                gain,
            )
            self._last = position
            return position

        raise SelfMarkerNotFound(
            f"定位跳变 {jump:.1f}px 超过上限 {self._max_jump_px:.0f}px，"
            f"且置信度未明显提升（{last.confidence:.3f} -> {position.confidence:.3f}，"
            f"增益 {gain:+.3f} < {self._confidence_gain:.3f}）："
            f"疑似误认到其他高饱和元素，本帧定位不可信"
            f"（上一帧 ({last.minimap_x:.1f}, {last.minimap_y:.1f})，"
            f"本帧 ({position.minimap_x:.1f}, {position.minimap_y:.1f})）"
        )

    def detect(self, frame: Frame, minimap: MinimapRoi) -> SelfPosition:
        """在 minimap 区域内定位角色标记（真实黄色实心块）；找不到时抛 SelfMarkerNotFound。"""
        patch = np.ascontiguousarray(minimap.crop(frame).data, dtype=np.uint8)
        if patch.ndim != 3 or patch.shape[2] != 3:
            raise SelfLocatorError(f"小地图裁剪结果不是三通道 RGB：{patch.shape}")

        hsv = _rgb_to_hsv(patch)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        hue_mask = cv2.inRange(
            hsv,
            np.array([self._hue_lo, self._sat_lo, 0], dtype=np.uint8),
            np.array([self._hue_hi, 255, 255], dtype=np.uint8),
        )
        bright_floor = _otsu_floor(val[hue_mask > 0], floor=self._value_lo, cap=self._value_cap)
        marker = ((hue_mask > 0) & (val >= bright_floor)).astype(np.uint8)

        brown = _brown_mask(patch)
        if brown.any():
            kernel = np.ones((BROWN_DILATE_KERNEL, BROWN_DILATE_KERNEL), dtype=np.uint8)
            brown_dilated = cv2.dilate(brown, kernel, iterations=1)
            marker = np.where(brown_dilated > 0, 0, marker).astype(np.uint8)

        roi_area = minimap.area
        area_lo = max(self._min_area, int(roi_area * 0.00005))
        area_hi = max(area_lo + 1, int(roi_area * self._max_area_ratio))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(marker, 8)
        if count <= 1:
            raise SelfMarkerNotFound(
                f"小地图内没有命中色相的像素（H∈[{self._hue_lo},{self._hue_hi}]、"
                f"S>={self._sat_lo}、V>={self._value_lo}）"
            )

        best: tuple[float, int, int] | None = None
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < area_lo or area > area_hi:
                continue
            box_w = int(stats[label, cv2.CC_STAT_WIDTH])
            box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if box_w <= 0 or box_h <= 0:
                continue
            ratio = max(box_w, box_h) / min(box_w, box_h)
            if ratio > 3.0:
                continue
            score = float(area) * (1.0 / ratio)
            if best is None or score > best[0]:
                best = (score, label, area)
        if best is None:
            raise SelfMarkerNotFound(
                "小地图内没有满足面积/长宽比约束的角色标记连通块"
                f"（面积区间 [{area_lo}, {area_hi}]）"
            )

        _, label, area = best
        center_x = float(centroids[label][0])
        center_y = float(centroids[label][1])
        component = labels == label
        component_sat = float(np.mean(sat[component]))
        component_val = float(np.mean(val[component]))
        box_w = int(stats[label, cv2.CC_STAT_WIDTH])
        box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        compactness = float(area) / float(box_w * box_h)
        confidence = _clip01(
            0.5 * compactness + 0.25 * (component_sat / 255.0) + 0.25 * (component_val / 255.0)
        )
        if confidence < self._min_confidence:
            raise SelfMarkerNotFound(
                f"角色标记置信度 {confidence:.3f} 低于阈值 {self._min_confidence}"
            )

        position = SelfPosition(
            minimap_x=center_x,
            minimap_y=center_y,
            minimap=minimap,
            confidence=confidence,
            source=SOURCE_SELF_MARKER,
            dot_area=int(area),
            dot_bbox=(
                int(stats[label, cv2.CC_STAT_LEFT]),
                int(stats[label, cv2.CC_STAT_TOP]),
                box_w,
                box_h,
            ),
        )
        return self._apply_continuity_filter(position)

    def __str__(self) -> str:
        return (
            f"SelfMarkerDetector(hue=[{self._hue_lo},{self._hue_hi}] "
            f"sat>={self._sat_lo} value>={self._value_lo} "
            f"min_confidence={self._min_confidence})"
        )


class SelfLocator:
    """小地图定位 + 黄点定位的组合入口（每帧只做一次外框定位）。"""

    def __init__(
        self,
        *,
        frame_locator: MinimapFrameLocator | None = None,
        marker_detector: SelfMarkerDetector | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise SelfLocatorError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        self._frame_locator = (
            MinimapFrameLocator(min_confidence=min_confidence)
            if frame_locator is None
            else frame_locator
        )
        self._marker_detector = (
            SelfMarkerDetector(min_confidence=min_confidence)
            if marker_detector is None
            else marker_detector
        )
        self._min_confidence = float(min_confidence)
        # 上一次**成功定位**用的小地图外框：外框定位器偶发误判时的回退依据。
        self._last_minimap: MinimapRoi | None = None

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    @property
    def last_minimap(self) -> MinimapRoi | None:
        """上一次成功定位用的小地图外框（供诊断/测试读取）。"""
        return self._last_minimap

    def reset_tracking(self) -> None:
        """清空全部历史（换地图、重新标定后调用）。"""
        self._last_minimap = None
        self._marker_detector.reset_tracking()

    @property
    def frame_locator(self) -> MinimapFrameLocator:
        """小地图外框定位器。"""
        return self._frame_locator

    @property
    def marker_detector(self) -> SelfMarkerDetector:
        """黄点检测器。"""
        return self._marker_detector

    def locate_minimap(self, frame: Frame) -> MinimapRoi:
        """只定位小地图外框。"""
        return self._frame_locator.locate(frame)

    def diagnose_minimap(self, frame: Frame) -> LocatorDiagnosis:
        """只做外框定位的诊断（保留全部候选与淘汰原因，不抛异常）。

        给 --debug-locator 用：定位失败时也要能拿到「N 个候选分别死在哪一条判据」。
        注入外框模板时无法逐候选诊断，退化为「用最终结果构造一条诊断」。
        """
        bgr = _as_bgr_array(frame)
        frame_shape = (int(bgr.shape[0]), int(bgr.shape[1]))
        if self._frame_locator.has_template:
            try:
                roi = self._frame_locator.locate(frame)
            except MinimapFrameNotFound as exc:
                return LocatorDiagnosis(
                    frame_shape=frame_shape,
                    candidates=(),
                    selected=None,
                    candidate_counts={"template_injected": 0},
                    passed_count=0,
                    note=f"注入模板分支无法逐候选诊断：{exc}",
                )
            return LocatorDiagnosis(
                frame_shape=frame_shape,
                candidates=(),
                selected=roi,
                candidate_counts={"template_injected": 1},
                passed_count=1,
            )
        return self._frame_locator.diagnose(bgr)

    def locate(self, frame: Frame) -> SelfPosition:
        """定位角色；失败或置信度不足时抛 SelfLocatorError 的子类。"""
        minimap = self._frame_locator.locate(frame)
        if minimap.confidence < self._min_confidence:
            raise MinimapFrameNotFound(
                f"小地图置信度 {minimap.confidence:.3f} 低于阈值 {self._min_confidence}"
            )
        try:
            position = self._marker_detector.detect(frame, minimap)
        except SelfMarkerNotFound as exc:
            # 外框定位器偶发误判（实测 8 帧里 3 次把 518x518 报成 203x203），
            # 真实黄点落在误判框外，表现为"间歇性定位为 null"。
            # 用上一次成功的外框重试：若那里能找到黄点，说明是外框误判而非真的丢了。
            position = self._retry_with_last_minimap(frame, minimap, exc)

        if not position.is_confident(self._min_confidence):
            raise SelfMarkerNotFound(
                f"黄点置信度 {position.confidence:.3f} 低于阈值 {self._min_confidence}"
            )
        self._last_minimap = position.minimap
        return position

    def _retry_with_last_minimap(
        self, frame: Frame, minimap: MinimapRoi, original: SelfMarkerNotFound
    ) -> SelfPosition:
        """外框疑似误判时，用上一次成功的外框重试一次黄点检测。

        只在"新外框里找不到黄点、而旧外框里找得到"时采纳旧外框——
        这正好区分了「外框误判」与「角色真的丢失」：后者两个外框都找不到。
        """
        last = self._last_minimap
        if last is None or (last.left, last.top, last.width, last.height) == (
            minimap.left,
            minimap.top,
            minimap.width,
            minimap.height,
        ):
            raise original
        try:
            position = self._marker_detector.detect(frame, last)
        except (SelfMarkerNotFound, SelfLocatorError, CaptureRoiError):
            raise original from None
        LOGGER.info(
            "外框疑似误判（%s），已回退到上一次外框 %s 并找到黄点",
            minimap,
            last,
        )
        return position

    def __str__(self) -> str:
        return (
            f"SelfLocator(min_confidence={self._min_confidence}, "
            f"frame_locator={self._frame_locator}, marker_detector={self._marker_detector})"
        )