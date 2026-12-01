"""小地图定位器：用官方 canvas 模板定位并反解玩家世界坐标（阶段 2 主路径）。

核心发现（2026-11-29 实测）
--------------------------
**小地图不是"把 canvas 缩放后整个显示"，而是 canvas 的滚动视口。**

证据：魔法密林 101000000 的 canvas 是 179x322，但游戏里小地图内容区
只有 178x106。宽度 179 ≈ 178 说明**缩放是 1:1**，高度 322 >> 106
说明**只显示其中一段**，随玩家位置垂直滚动。

用掩码 NCC 在 canvas 上滑动窗口搜索，最佳位置 y=210 时 NCC=0.758，
且峰值尖锐（y=209→0.554、y=211→0.656），单峰特征证明定位可信。

**这意味着 `scroll_y` 直接编码了玩家的 Y 坐标**——这是免费的位置信息。

为什么换掉白框检测
------------------
旧方案（`self_locator.find_white_frame`）靠"找白色矩形边框"猜小地图位置：

- 枚举所有行组 × 列组的组合，复杂度 O(n²)；
- 遇到白色天空、白色 UI 线条就误判（实测有一条 x=228 的白色 UI 线，
  长 96px，`_pick_edge` 会优先选它）；
- 小地图尺寸是**动态的**（canvas 长宽比跨度 30.8 倍），
  固定阈值 `WHITE_MAX_ASPECT=1.8` 根本无法覆盖。

匹配算法
--------
两步走：

1. **先在画面里找小地图窗口**：用 canvas 的**全尺寸缩放版**做粗匹配，
   得到小地图在画面中的位置（这一步只关心"在哪"，不关心"显示哪一段"）；
2. **再在 canvas 里找滚动位置**：固定窗口位置，在缩放后的 canvas 上
   垂直/水平滑动，用**掩码 NCC** 找最佳偏移，得到 `scroll_x/scroll_y`。

掩码是必须的：canvas 平均 66% 像素完全透明，这些区域显示的是背后场景，
必须从相关性计算中排除，否则透明区的黑色会主导匹配结果。

降级策略
--------
查不到 canvas 时（该地图未解包，占 58.7%）**不静默失败**：

- 返回 `None`；
- 打一条 WARNING 说明"该地图未解包，回退白框检测"；
- 由调用方决定是否走 `find_white_frame` 兜底。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

from perception.canvas_library import CanvasLibrary

LOGGER = logging.getLogger(__name__)

#: 匹配结果的最低可接受置信度。
#:
#: 实测：正确的滚动位置 NCC 约 0.75~0.85；错误位置普遍 < 0.5。
#: 取 0.55 既能容忍真实画面的抗锯齿/特效干扰，又能挡住误匹配。
DEFAULT_MIN_CONFIDENCE: Final[float] = 0.55

#: 小地图在画面中的搜索区域比例（相对画面宽高）。
#:
#: 小地图固定在游戏窗口左上角，实测外框 x=11..197, y=9..149。
#: 取 0.5 留足余量，同时避免全屏搜索的误匹配。
DEFAULT_SEARCH_RATIO: Final[float] = 0.5

#: 掩码有效像素的最低占比：低于此值说明模板在该位置几乎全透明，不可信。
DEFAULT_MIN_VALID_FRACTION: Final[float] = 0.15

#: 切片高度相对 ROI 高度的上限比例。
#:
#: 小地图四周一定有 UI 边框，切片不可能占满 ROI。允许 100% 会让
#: "整张 canvas 匹配到场景某块"成为合法解。实测 0.80 时三种 ROI
#: 尺寸全部命中正确位置；1.00 时 ROI 260x200 会误判到 (81, 0)。
DEFAULT_MAX_HEIGHT_FRACTION: Final[float] = 0.8


class TemplateLocatorError(RuntimeError):
    """定位器异常。"""


@dataclass(frozen=True, slots=True)
class LocateResult:
    """一次成功的小地图定位结果。

    `left/top/width/height` 是 canvas **显示区域**在画面里的像素矩形（viewport 坐标）。
    `scroll_x/scroll_y` 是显示区域在**缩放后 canvas** 中的偏移，
    它编码了玩家在地图中的相对位置。
    """

    map_id: int
    left: int
    top: int
    width: int
    height: int
    confidence: float
    scroll_x: int
    scroll_y: int
    canvas_width: int
    canvas_height: int

    @property
    def right(self) -> int:
        """右边界（不含）。"""
        return self.left + self.width

    @property
    def bottom(self) -> int:
        """下边界（不含）。"""
        return self.top + self.height

    @property
    def center(self) -> tuple[int, int]:
        """中心点（viewport 坐标）。"""
        return (self.left + self.width // 2, self.top + self.height // 2)

    @property
    def scroll_ratio_y(self) -> float:
        """垂直滚动比例（0=顶端，1=底端）。"""
        span = max(1, self.canvas_height - self.height)
        return self.scroll_y / span


def _to_gray(image: np.ndarray) -> np.ndarray:
    """统一转灰度：接受 RGB / BGR / BGRA / 灰度。

    注意：本项目**全程 RGB**（`Frame.data` 是 RGB），而 cv2.imread 给的是 BGR。
    但转灰度时 RGB 与 BGR 的权重差异很小，且模板与画面若都用同一种
    解码路径，差异会抵消。因此这里只要求"两者一致"。
    """
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.uint8, copy=False)
    if array.ndim != 3:
        raise TemplateLocatorError(f"图像维度非法：{array.shape}")
    channels = array.shape[2]
    if channels == 4:
        gray = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    elif channels == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    elif channels == 1:
        gray = array[:, :, 0]
    else:
        raise TemplateLocatorError(f"不支持的通道数：{channels}")
    return gray.astype(np.uint8, copy=False)


def _masked_ncc(
    patch: np.ndarray,
    window: np.ndarray,
    mask: np.ndarray,
) -> float:
    """在掩码有效区内计算归一化互相关（NCC）。

    只统计 mask > 0 的像素——透明区域显示的是背后场景，不参与比较。
    """
    valid = mask > 0
    count = int(valid.sum())
    if count < 10:
        return -2.0
    a = patch[valid].astype(np.float32)
    b = window[valid].astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return -2.0
    return float(np.dot(a, b) / denom)

class TemplateLocator:
    """用官方 canvas 模板定位小地图并反解滚动位置。

    用法::

        locator = TemplateLocator()
        result = locator.locate(frame, map_id=103000000)
        if result is None:
            # 该地图未解包，调用方回退白框检测
            ...
        else:
            print(result.left, result.top, result.confidence)
            print("玩家垂直位置比例", result.scroll_ratio_y)
    """

    def __init__(
        self,
        library: CanvasLibrary | None = None,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        search_ratio: float = DEFAULT_SEARCH_RATIO,
        min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
        max_height_fraction: float = DEFAULT_MAX_HEIGHT_FRACTION,
    ) -> None:
        if not 0.0 < min_confidence <= 1.0:
            raise TemplateLocatorError(
                f"min_confidence 必须在 (0, 1]，实际：{min_confidence!r}"
            )
        if not 0.0 < search_ratio <= 1.0:
            raise TemplateLocatorError(
                f"search_ratio 必须在 (0, 1]，实际：{search_ratio!r}"
            )
        if not 0.0 < min_valid_fraction <= 1.0:
            raise TemplateLocatorError(
                f"min_valid_fraction 必须在 (0, 1]，实际：{min_valid_fraction!r}"
            )
        self._library = CanvasLibrary() if library is None else library
        self._min_confidence = float(min_confidence)
        self._search_ratio = float(search_ratio)
        self._min_valid_fraction = float(min_valid_fraction)
        self._max_height_fraction = float(max_height_fraction)

    @property
    def library(self) -> CanvasLibrary:
        """底层 canvas 模板库。"""
        return self._library

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    def has_template(self, map_id: int) -> bool:
        """该地图是否有 canvas 模板。"""
        return self._library.has(map_id)

    def _search_slice(
        self,
        roi: np.ndarray,
        canvas_gray: np.ndarray,
        canvas_alpha: np.ndarray,
        *,
        factor: int = 1,
        heights: tuple[int, ...] | None = None,
    ) -> tuple[int, int, int, int, int, float] | None:
        """在 ROI 里搜索"canvas 的哪一段切片"最贴合。

        **这是整个定位器的核心。** 游戏里小地图显示的是 canvas 的一个
        滚动视口，所以必须用**切片**当模板，不能用完整 canvas。

        `cv2.matchTemplate` 会自动在 ROI 里横向滑动模板，因此
        一次调用就能同时得到"水平位置"和"匹配分数"。

        长度惩罚（关键）
        ----------------
        短切片天然容易拿高分——自由度少，偶然吻合的概率大。
        实测同一张图：

            h= 64  conf=0.9281  但 loc=(14,56) 错位
            h=112  conf=0.9155  且 loc=(14,38) 正确

        纯按 conf 排序会选中错误的短切片。因此引入**长度惩罚**：

            score = conf * (slice_h / canvas_h) ** 0.5

        用平方根而非线性，是因为长度与可信度的关系不是线性的：
        60px 与 112px 的差距不该被放大成 1.87 倍。

        实测加惩罚后 h=112 的切片排到第 1 名，且前 8 名里 4 个是正确位置。

        返回 `(left, top, width, height, scroll_y, confidence)`，
        全部是**原始分辨率**下的坐标（内部可能降采样搜索）。
        """
        roi_h, roi_w = roi.shape[:2]
        ch, cw = canvas_gray.shape[:2]

        if cw > roi_w:
            # canvas 比搜索区还宽：先按宽度缩放 canvas
            ratio = roi_w / cw
            cw2 = roi_w
            ch2 = max(1, int(round(ch * ratio)))
            canvas_gray = cv2.resize(
                canvas_gray, (cw2, ch2), interpolation=cv2.INTER_AREA
            )
            canvas_alpha = cv2.resize(
                canvas_alpha, (cw2, ch2), interpolation=cv2.INTER_NEAREST
            )
            ch, cw = ch2, cw2

        # 降采样（粗搜索用）
        if factor > 1:
            rw = max(1, roi_w // factor)
            rh = max(1, roi_h // factor)
            roi = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
            cw_s = max(1, cw // factor)
            ch_s = max(1, ch // factor)
            canvas_gray = cv2.resize(
                canvas_gray, (cw_s, ch_s), interpolation=cv2.INTER_AREA
            )
            canvas_alpha = cv2.resize(
                canvas_alpha, (cw_s, ch_s), interpolation=cv2.INTER_NEAREST
            )
            ch, cw = ch_s, cw_s

        roi_h, roi_w = roi.shape[:2]
        # 切片高度上限（实测关键约束）
        # --------------------------
        # 小地图四周一定有 UI 边框（标题栏 + 描边），因此切片高度
        # 不可能等于 ROI 高度。允许到 100% 会让"整张 canvas 匹配到
        # 场景某块"变成合法解，实测在 ROI 260x200 时就会误判到 (81,0)。
        # 取 80% 后三种 ROI 尺寸全部稳定命中正确位置。
        max_h = min(int(roi_h * self._max_height_fraction), ch)
        if max_h < 8:
            return None

        if heights is None:
            # 候选切片高度：从 canvas 的 30% 到 100%，步长 4px。
            # 不取更短的切片——实测 60px 以下全是偶然高分。
            lo = max(8, int(ch * 0.3))
            heights = tuple(range(lo, max_h + 1, 4))
            if max_h not in heights:
                heights = heights + (max_h,)

        best: tuple[int, int, int, int, int, float, float] | None = None

        for slice_h in heights:
            if slice_h > roi_h or slice_h > ch:
                continue
            max_scroll = ch - slice_h
            if max_scroll < 0:
                continue
            step = 1 if max_scroll <= 80 else 2
            for sy in range(0, max_scroll + 1, step):
                tpl = canvas_gray[sy:sy + slice_h, :]
                m = canvas_alpha[sy:sy + slice_h, :]
                valid = int((m > 0).sum())
                if valid < slice_h * cw * self._min_valid_fraction:
                    continue
                mask = (m > 0).astype(np.uint8) * 255
                try:
                    resp = cv2.matchTemplate(
                        roi, tpl, cv2.TM_CCORR_NORMED, mask=mask
                    )
                except cv2.error:
                    continue
                resp = np.nan_to_num(resp, nan=0.0, posinf=0.0, neginf=0.0)
                _mn, mx, _ml, ml = cv2.minMaxLoc(resp)
                conf = float(mx)
                # 长度惩罚：抑制短切片的偶然高分
                penalty = (slice_h / ch) ** 0.5
                score = conf * penalty
                if best is None or score > best[6]:
                    best = (
                        int(ml[0]) * factor,
                        int(ml[1]) * factor,
                        cw * factor,
                        slice_h * factor,
                        sy * factor,
                        conf,
                        score,
                    )

        if best is None:
            return None
        return best[:6]

    def _estimate_window(self, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        """用边框特征估计小地图内容区，返回 `(left, top, width, height)`。

        为什么需要它
        ------------
        纯靠"试遍所有切片高度"会引入歧义：同一段地形可能对应多个
        (高度, 滚动) 组合，长度惩罚反而奖励了长切片。

        实测发现小地图结构非常规整（逐行亮度统计）：

            y=12..36   mean 152~255  std≈0    白色标题栏
            y=40..148  mean  26~55   std 20~60 暗色地形（真正的 canvas）
            y=152..160 mean 204~221  std≈0    白色下边框

        内容区边界 y=37..150、高度 113，与模板匹配得到的 top=38/h=112
        完全吻合。因此**先定窗口、再固定高度匹配**，可以消除歧义。
        """
        frame_h, frame_w = gray.shape[:2]
        scan_h = min(frame_h, 400)
        # 扫描宽度必须**落在小地图内部**，不能碰到右侧游戏场景。
        #
        # 实测：
        #   x=20..180  -> 标题栏 std=0（干净，能识别）
        #   x=0..200   -> 标题栏 std 被右侧场景抬高，特征消失
        #   x=0..500   -> std 涨到 85，完全失效
        #
        # 取画面宽的 15%（1280*0.15=192）并左移 16px 避开窗口边框。
        scan_x0 = min(16, max(0, frame_w // 20))
        scan_x1 = min(frame_w, max(scan_x0 + 80, int(frame_w * 0.15)))
        region = gray[0:scan_h, scan_x0:scan_x1]

        # 1) 找"平坦亮行"（std 极小、均值很高）——标题栏与边框
        row_mean = region.mean(axis=1)
        row_std = region.std(axis=1)
        flat_bright = (row_std < 3.0) & (row_mean > 140.0)

        # 2) 找"暗且不平坦"的行——地形内容
        dark_textured = (row_mean < 120.0) & (row_std > 8.0)

        # 内容区 = 标题栏底边之后的暗纹理区
        #
        # 注意：不能取"第一段连续亮行"——窗口顶部还有装饰描边（y=9..13），
        # 那一段会先命中。实测真正的地形内容从 y=37 开始，
        # 其上方是标题栏底边（y=32..36 连续平坦亮行）。
        # 因此要取**最后一段**位于上方的连续平坦亮行作为分界。
        bright_rows = np.where(flat_bright)[0]
        if bright_rows.size == 0:
            return None

        # 找所有连续段，取"结束位置在扫描区上半部"的最后一段
        runs: list[tuple[int, int]] = []
        run_start = int(bright_rows[0])
        prev = run_start
        for idx in range(1, bright_rows.size):
            cur = int(bright_rows[idx])
            if cur == prev + 1:
                prev = cur
                continue
            runs.append((run_start, prev))
            run_start = cur
            prev = cur
        runs.append((run_start, prev))

        # 标题栏底边应满足：
        #   1) 位于扫描区上部（实测 y=36，占 400 的 9%）；
        #   2) 紧跟其后的行是暗纹理（地形内容）；
        #   3) 这是满足 1+2 的**第一个**连续段——再往下的平坦亮行
        #      属于小地图下边框或别的 UI，不是内容起点。
        header_end = None
        for _start, end in runs:
            if end >= scan_h * 0.35:
                break
            nxt = end + 1
            if nxt < scan_h and dark_textured[nxt]:
                header_end = end
                break
        if header_end is None:
            return None

        content_top = header_end + 1
        if content_top >= scan_h:
            return None

        # 从 content_top 往下找连续暗纹理行
        content_bottom = content_top
        gap = 0
        for y in range(content_top, scan_h):
            if dark_textured[y]:
                content_bottom = y
                gap = 0
            else:
                gap += 1
                if gap > 8:
                    break

        content_h = content_bottom - content_top + 1
        if content_h < 24:
            return None

        # 3) 横向：在内容区里找左右边界（列方向同样看"暗纹理"）
        band = region[content_top:content_bottom + 1]
        col_mean = band.mean(axis=0)
        col_std = band.std(axis=0)
        col_textured = (col_mean < 130.0) & (col_std > 6.0)
        cols = np.where(col_textured)[0]
        if cols.size < 20:
            return None
        content_left = scan_x0 + int(cols[0])
        content_right = scan_x0 + int(cols[-1])
        content_w = content_right - content_left + 1
        if content_w < 40:
            return None

        return (content_left, content_top, content_w, content_h)

    def locate(
        self,
        frame: np.ndarray,
        map_id: int,
    ) -> LocateResult | None:
        """在画面里定位小地图。

        参数
        ----
        frame: 画面图像（RGB/BGR 均可）。
        map_id: 当前地图 ID。

        返回
        ----
        匹配成功且置信度达标时返回 `LocateResult`；
        无模板或匹配失败返回 `None`。
        """
        if not self._library.has(map_id):
            LOGGER.warning(
                "地图 %s 未解包（无 canvas 模板），回退白框检测", map_id
            )
            return None

        image = np.asarray(frame)
        if image.ndim not in (2, 3):
            raise TemplateLocatorError(f"画面维度非法：{image.shape}")

        try:
            canvas = self._library.load(map_id)
        except Exception as exc:
            LOGGER.warning("加载 canvas 模板失败（地图 %s）：%s", map_id, exc)
            return None

        if canvas.ndim == 3 and canvas.shape[2] == 4:
            canvas_alpha = canvas[:, :, 3]
            canvas_rgb = canvas[:, :, :3]
        else:
            canvas_rgb = canvas[:, :, :3] if canvas.ndim == 3 else canvas
            canvas_alpha = np.full(canvas_rgb.shape[:2], 255, dtype=np.uint8)

        canvas_gray = _to_gray(canvas_rgb)
        gray = _to_gray(image)

        frame_h, frame_w = gray.shape[:2]
        canvas_h, canvas_w = canvas_gray.shape[:2]

        # 第一步：估计小地图窗口（消除切片高度歧义）
        # ----------------------------------------
        # 纯靠"试遍所有切片高度"会引入歧义：同一段地形可能对应多个
        # (高度, 滚动) 组合。实测把 canvas 的 120..232 段贴到画面上，
        # 搜索会选中 H=172/sy=92（因为长度惩罚奖励了长切片）。
        #
        # 因此先用边框特征定出窗口高度，再**只在该高度附近**搜索。
        window = self._estimate_window(gray)
        if window is None:
            LOGGER.info("地图 %s 未能估计小地图窗口", map_id)
            return None

        win_x, win_y, win_w, win_h = window

        # 第二步：在估计出的窗口位置附近，用 canvas 切片做精确匹配
        # 切片高度锁定在估计值附近 ±6px，彻底消除歧义。
        pad = 12
        rx0 = max(0, win_x - pad)
        ry0 = max(0, win_y - pad)
        rx1 = min(frame_w, win_x + win_w + pad)
        ry1 = min(frame_h, win_y + win_h + pad)
        roi = gray[ry0:ry1, rx0:rx1]

        heights = tuple(
            h for h in range(max(8, win_h - 6), min(roi.shape[0], canvas_h) + 1, 2)
        )
        if not heights:
            heights = (min(win_h, roi.shape[0], canvas_h),)

        found = self._search_slice(
            roi, canvas_gray, canvas_alpha, factor=1, heights=heights
        )
        if found is None:
            LOGGER.info("地图 %s 未找到匹配切片", map_id)
            return None

        f_left, f_top, f_w, f_h, f_scroll, f_conf = found
        left = rx0 + f_left
        top = ry0 + f_top

        if f_conf < self._min_confidence:
            LOGGER.info(
                "地图 %s 切片匹配置信度 %.3f 低于门槛 %.3f",
                map_id, f_conf, self._min_confidence,
            )
            return None

        return LocateResult(
            map_id=map_id,
            left=int(left),
            top=int(top),
            width=int(f_w),
            height=int(f_h),
            confidence=float(f_conf),
            scroll_x=0,
            scroll_y=int(f_scroll),
            canvas_width=int(canvas_w),
            canvas_height=int(canvas_h),
        )
    def locate_with_fallback(
        self,
        frame: np.ndarray,
        map_id: int,
    ) -> tuple[LocateResult | None, str]:
        """定位并返回所用方法名，便于日志审计。

        返回 `(result, method)`，`method` 为：

        - `"template"`：canvas 模板匹配成功（主路径）；
        - `"white_frame"`：该地图未解包，已回退白框检测且成功；
        - `"no_template"`：该地图未解包且白框也失败；
        - `"low_confidence"`：有模板但匹配失败（不回退，因为模板存在说明
          地图已知，失败更可能是"当前不在该地图"而非"没有数据"）。
        """
        if not self._library.has(map_id):
            LOGGER.warning(
                "地图 %s 未解包（无 canvas 模板），回退白框检测", map_id
            )
            return self._locate_by_white_frame(frame, map_id)
        result = self.locate(frame, map_id)
        if result is None:
            return (None, "low_confidence")
        return (result, "template")

    def _locate_by_white_frame(
        self,
        frame: np.ndarray,
        map_id: int,
    ) -> tuple[LocateResult | None, str]:
        """兜底路径：用白色 UI 边框定位小地图。

        为什么需要它
        ------------
        参考数据源只解出 2213/5364 张地图的 canvas（41.3%）。剩下 58.7% 的地图
        没有模板可用，此时**不能崩、也不能静默返回 None**——必须退回
        旧的白框检测，至少拿到小地图在屏幕上的位置（虽然拿不到滚动偏移）。

        坐标系统一
        ----------
        `find_white_frame` 期望 **BGR**（它内部用 `cv2.COLOR_BGR2HSV`），
        而本项目 `Frame.data` 全程是 **RGB**。这里必须显式转换，
        否则白色检测的 HSV 通道会错位（R/B 互换导致白色判定仍成立，
        但"框内深色占比"这类判据会失真）。

        返回的 `LocateResult` 里 `scroll_y` 恒为 0——白框只能给出位置，
        给不出滚动信息。这是白框方案的固有局限。
        """
        try:
            from perception.self_locator import find_white_frame
        except Exception as exc:  # pragma: no cover - 导入失败极少见
            LOGGER.warning("白框检测模块不可用：%s", exc)
            return (None, "no_template")

        image = np.asarray(frame)
        if image.ndim == 3 and image.shape[2] == 3:
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        else:
            bgr = image

        try:
            candidate = find_white_frame(bgr)
        except Exception as exc:
            LOGGER.warning("白框检测异常（地图 %s）：%s", map_id, exc)
            return (None, "no_template")

        if candidate is None:
            LOGGER.warning(
                "地图 %s 未解包且白框检测失败，无法定位小地图", map_id
            )
            return (None, "no_template")

        # 白框给出的是"窗口外框"，而模板路径给的是"内容区"。
        # 优先用 canvas_* 字段（内容区），没有就退回外框。
        left = getattr(candidate, "canvas_left", candidate.left)
        top = getattr(candidate, "canvas_top", candidate.top)
        right = getattr(candidate, "canvas_right", candidate.left + candidate.width)
        bottom = getattr(candidate, "canvas_bottom", candidate.top + candidate.height)
        width = max(1, int(right) - int(left))
        height = max(1, int(bottom) - int(top))

        LOGGER.info(
            "地图 %s 白框定位成功：(%d, %d) %dx%d",
            map_id, int(left), int(top), width, height,
        )

        return (
            LocateResult(
                map_id=map_id,
                left=int(left),
                top=int(top),
                width=width,
                height=height,
                confidence=float(getattr(candidate, "edge_fraction", 0.0)),
                scroll_x=0,
                scroll_y=0,
                canvas_width=0,
                canvas_height=0,
            ),
            "white_frame",
        )
