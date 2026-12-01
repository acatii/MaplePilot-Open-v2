"""拼接建图：用相位相关把多帧画面按累积位移铺到同一张画布上。

.. deprecated:: 2026-11-29
   **本模块已废弃，不要在新代码里使用。**

   废弃原因：它是"没有地图数据时靠视觉拼接建图"的兜底方案。
   参考数据源客户端解包成功后，我们已拿到 5364 张地图的权威 `foothold` 数据
   （33 万段平台、1 万条绳梯、1.9 万传送门），不再需要拼接。

   替代方案：`spatial/beidou_map.py`（直接读官方地图骨架）。

   为什么暂时保留：`scripts/build_map_prototype.py` 与 `tests/test_map_stitch.py`
   仍引用它。阶段 4 完成后一并删除。

---

本模块是 `scripts/build_map_prototype.py` 的**核心逻辑正式落地**（`AGENTS.md` 3.4
点名的「原型必须落地」病根）。脚本只剩抓帧/交互/命令行，数学与图像处理都在这里，
因此可以正常 `import`、可以被单元测试直接覆盖，不再依赖 `importlib` 动态加载。

设计边界（为什么是现在这样）
============================

**只做平移，不做旋转/透视**：游戏镜头固定，角色走动不改变相机姿态，
帧间差异近似纯平移。这是刻意收窄的边界，不是能力缺失。

**为什么用相位相关而不是特征点匹配**：冒险岛场景是大量重复纹理（草地、砖块、树叶），
ORB/SIFT 会匹配到大量错误对应点；相位相关基于整幅频谱，对重复纹理反而稳健，
且直接给出亚像素平移量。见 DECISIONS.md ADR-3。

**位移方向约定**：`cv2.phaseCorrelate(prev, cur)` 满足 `prev[x] == cur[x+dx]`，
即内容移动了 `dx`。因此把 cur 对齐到 prev 的画布位置时，偏移是 **`-dx`** 而不是 `+dx`。
符号已用真实客户端帧做归一化互相关（NCC）交叉验证：放 `-dx` 时 NCC 0.85~0.90，
放 `+dx` 时只有 0.43~0.46。

**两类掩码，用途完全不同**（见 DECISIONS.md ADR-4 / ADR-5）：

- `UI_MASKS`（小地图/任务告示/计时/快捷栏）：**估计位移时**屏蔽。它们帧间完全不动，
  不屏蔽会把全局位移往 0 拉。
- `SCREEN_FIXED_MASKS`（角色/鼠标指针）：**只在合成时**跳过后续帧的对应像素。
  绝不参与位移估计——实测三种屏蔽方案都会在两帧同一屏幕位置造出"静止结构"，
  反而把相关性峰值拉到 dx=0（合成帧上 dx 从 -100 变成 0）。

依赖边界
========

本模块只依赖 `numpy` 与 `cv2`，**不 import capture / perception / loop / input / safety**，
符合 spatial 的分层约束（见 `tests/test_stage3_constraints.py`）。
输入是裸 `numpy` 数组而不是 `capture.provider.Frame`，正是为了避免反向依赖。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np

#: 固定 UI 遮挡区，用**相对比例** (left, top, width, height) 表示，取值 0~1。
#: 这些控件在帧间完全不动，会把相位相关往 0 拉，因此只在**估计位移**时屏蔽；
#: 拼图时首帧仍完整保留，让 UI 只出现一次，而不是每帧叠一层"鬼影"。
#:
#: 为什么用比例而不是绝对像素：实测数据来自 1280x720 客户端，但换分辨率/窗口
#: 缩放后绝对像素会错位——历史上 320x180 的测试图被左上掩码盖掉了 96% 面积，
#: 导致位移恒为 0。比例表示对任意帧尺寸都能覆盖到同一块 UI。
#: 括号内为 1280x720 下的等效像素，便于对照实测值。
UI_MASKS: Final[tuple[tuple[float, float, float, float], ...]] = (
    (12 / 1280, 35 / 720, 163 / 1280, 160 / 720),      # 小地图窗口  (12,35,163,160)
    (1050 / 1280, 85 / 720, 220 / 1280, 55 / 720),     # 右上任务告示 (1050,85,220,55)
    (1145 / 1280, 18 / 720, 130 / 1280, 45 / 720),     # 右上计时    (1145,18,130,45)
    (0.0, 630 / 720, 1.0, 90 / 720),                   # 底部快捷栏  (0,630,1280,90)
)

#: 屏幕固定物遮挡区（角色 + 鼠标指针），同样用相对比例。
#:
#: 这是"幽灵"的根因：相机滚动时，任何**钉在屏幕上**的东西每帧都会
#: 在画布的不同位置被贴一次，于是拼出"一串幽灵"。实测差分图里能数
#: 出 10 个角色剪影 + 2 个手形指针。
#:
#: 关键实测（1280x720 真实客户端，帧6-14 相机持续滚动）：
#:   * 角色**不在屏幕正中心**。相机对角色有跟随死区，角色停在偏右偏下处。
#:     残差最大块 bbox=(720,431) 58x178，加 14px 边距后 (706,417) 86x206。
#:     反证：屏幕正中心 (640,360) 的时间标准差为 52.94，是典型"世界内容
#:     在动"，那里是纯地形，没有角色。
#:   * 鼠标指针是第二个屏幕固定物，低方差块 bbox=(852,419) 24x28，
#:     加 6px 边距后 (846,413) 36x40。不遮它，拼图里会留下 2 个手形幽灵。
#:
#: 这两块区域只在**非首帧**被跳过，首帧完整保留，让角色/指针只出现
#: 一次，作为"玩家起点"的视觉锚点。
SCREEN_FIXED_MASKS: Final[tuple[tuple[float, float, float, float], ...]] = (
    (706 / 1280, 417 / 720, 86 / 1280, 206 / 720),    # 玩家角色 (706,417,86,206)
    (846 / 1280, 413 / 720, 36 / 1280, 40 / 720),     # 鼠标指针 (846,413,36,40)
)

#: 相位相关响应的下限。低于此值认为两帧没有可靠的重叠关系，拒绝拼接。
#: 0.15 是保守值：真实客户端同场景相邻帧实测响应通常 >0.5。
MIN_PHASE_RESPONSE: Final[float] = 0.15

#: 未被任何帧覆盖的画布像素填充色（中性灰），避免被误读成"黑色地形"。
UNCOVERED_COLOR: Final[tuple[int, int, int]] = (40, 40, 40)


@dataclass(frozen=True)
class StitchStep:
    """相邻两帧之间的位移估计。

    `dx`/`dy` 是相位相关直接给出的值（内容移动量），
    `accepted` 表示该步响应是否达到 `MIN_PHASE_RESPONSE`。
    被拒绝的步不会推进画布偏移，但记录仍然保留，便于事后诊断。
    """

    from_index: int
    to_index: int
    dx: float
    dy: float
    response: float
    accepted: bool


MaskRegion = tuple[float, float, float, float]


def _scaled_mask(shape: tuple[int, int], regions: Sequence[MaskRegion]) -> np.ndarray:
    """把相对比例的区域列表按实际帧尺寸换算成布尔掩码。"""
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=bool)
    for left_r, top_r, w_r, h_r in regions:
        left = int(round(left_r * width))
        top = int(round(top_r * height))
        right = min(int(round((left_r + w_r) * width)), width)
        bottom = min(int(round((top_r + h_r) * height)), height)
        if right > left and bottom > top:
            mask[top:bottom, left:right] = True
    return mask


def ui_mask(shape: tuple[int, int]) -> np.ndarray:
    """返回布尔掩码：True 表示该像素属于固定 UI（估计位移时应忽略）。

    UI_MASKS 是相对比例，这里按实际帧尺寸换算成像素，因此换分辨率仍然对齐。
    """
    return _scaled_mask(shape, UI_MASKS)


def screen_fixed_mask(shape: tuple[int, int]) -> np.ndarray:
    """返回布尔掩码：True 表示该像素属于屏幕固定物（角色/指针），拼图时应跳过。

    位置由实测残差与低方差分析确定，见 `SCREEN_FIXED_MASKS` 的注释。
    """
    return _scaled_mask(shape, SCREEN_FIXED_MASKS)


def mask_ui(image: np.ndarray) -> np.ndarray:
    """把固定 UI 区域涂黑，返回新数组（不改原图）。仅用于位移估计。"""
    out = image.copy()
    out[ui_mask(out.shape)] = 0
    return out


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB -> 单通道灰度 float32（相位相关要求 float32/float64）。"""
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return gray.astype(np.float32)


def feather_weight(height: int, width: int) -> np.ndarray:
    """余弦羽化权重：中心 1、四边 0（抬到 1e-3 避免除零）。"""
    wy = np.hanning(height).astype(np.float32)
    wx = np.hanning(width).astype(np.float32)
    return np.clip(np.outer(wy, wx), 1e-3, None)


def estimate_shift(prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float, float]:
    """用相位相关估计 cur 相对 prev 的平移量，返回 (dx, dy, response)。

    dx/dy 的符号约定：内容右移 -> dx > 0（已用合成图验证）。

    这里**不**屏蔽玩家/指针区域：实测过三种做法（涂黑像素、二值权重乘汉宁窗、
    平滑权重乘汉宁窗），它们都会在两帧同一屏幕位置造出"静止结构"，反而把
    相关性峰值拉到 dx=0（320x180 合成帧上 dx 从 -100 变成 0）。
    真实客户端上角色占屏面积小、且相位相关本就对少量异常像素稳健，
    实测 14 帧全部估出正确位移，因此只在**合成阶段**跳过这些像素。
    """
    hann = cv2.createHanningWindow((prev_gray.shape[1], prev_gray.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(prev_gray, cur_gray, hann)
    return float(dx), float(dy), float(response)


def stitch(frames: Sequence[np.ndarray]) -> tuple[np.ndarray | None, list[StitchStep]]:
    """把多帧按累积位移铺到同一张画布上，返回 (拼图, 每步位移记录)。

    首帧放在画布原点偏移处；后续帧按累积位移放置。任何一步位移不可信时，
    该帧被跳过（记录 accepted=False），但已有拼图仍然保留。

    `frames` 是 `(height, width, 3)` 的 uint8 RGB 数组序列。
    """
    if not frames:
        return None, []

    grays = [to_gray(mask_ui(frame)) for frame in frames]
    height, width = grays[0].shape[:2]

    steps: list[StitchStep] = []
    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, len(frames)):
        dx, dy, resp = estimate_shift(grays[i - 1], grays[i])
        accepted = resp >= MIN_PHASE_RESPONSE
        steps.append(
            StitchStep(
                from_index=i - 1,
                to_index=i,
                dx=dx,
                dy=dy,
                response=resp,
                accepted=accepted,
            )
        )
        # 相位相关给出 a[x] == b[x+dx]，即内容移动了 dx；
        # 要把 b 放到画布上与 a 对齐，偏移必须是 -dx（已用真实帧 NCC 验证）。
        prev_x, prev_y = offsets[-1]
        offsets.append((prev_x - dx, prev_y - dy) if accepted else (prev_x, prev_y))

    xs = [o[0] for o in offsets]
    ys = [o[1] for o in offsets]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    canvas_w = int(round(max_x - min_x)) + width
    canvas_h = int(round(max_y - min_y)) + height
    if canvas_w <= 0 or canvas_h <= 0:
        return None, steps

    # 羽化加权融合：每帧贡献权重"中间高、边缘低"，重叠区做加权平均。
    # 直接"后写的覆盖先写的"会在多帧覆盖的边界留下硬接缝（实测明显），
    # 羽化后接缝被平滑掉，且对 ±1~2px 的累积漂移更宽容。
    acc = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    ui = ui_mask((height, width))
    fixed = screen_fixed_mask((height, width))
    feather = feather_weight(height, width)
    for i, (frame, (ox, oy)) in enumerate(zip(frames, offsets, strict=True)):
        x0 = int(round(ox - min_x))
        y0 = int(round(oy - min_y))
        # 首帧完整保留（UI 与角色只出现一次，作为起点锚点）；
        # 后续帧跳过 UI 与角色像素，避免叠出"幽灵"
        keep = np.ones((height, width), dtype=bool) if i == 0 else ~(ui | fixed)
        w = np.where(keep, feather, 0.0)
        acc[y0:y0 + height, x0:x0 + width] += frame.astype(np.float32) * w[..., None]
        weight_sum[y0:y0 + height, x0:x0 + width] += w

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    covered = weight_sum > 0
    canvas[covered] = np.clip(acc[covered] / weight_sum[covered][:, None], 0, 255).astype(np.uint8)
    # 没被任何帧覆盖的像素涂成中性灰，避免误读成"黑色地形"
    canvas[~covered] = UNCOVERED_COLOR
    return canvas, steps


def write_png(path: Path, image_rgb: np.ndarray) -> bool:
    """把 RGB 图像写成 PNG，返回是否成功。

    不用 `cv2.imwrite`：它在**非 ASCII 路径**上会静默返回 False（实测中文用户名
    目录下必然失败），且不抛异常，调用方很难察觉。改为 imencode + 字节写入，
    路径由 Python 处理，不受编码限制。
    """
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        return False
    try:
        path.write_bytes(buffer.tobytes())
    except OSError:
        return False
    return True


def read_png(path: Path) -> np.ndarray | None:
    """读 PNG 并转成 RGB，失败返回 None（同样规避非 ASCII 路径问题）。"""
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_images(directory: Path) -> list[np.ndarray]:
    """从目录读取已保存的 `frame_*.png`，按文件名排序返回 RGB 数组列表。

    供离线复算使用（不打开窗口、不抓帧）。
    """
    images: list[np.ndarray] = []
    for path in sorted(directory.glob("frame_*.png")):
        rgb = read_png(path)
        if rgb is not None:
            images.append(rgb)
    return images
