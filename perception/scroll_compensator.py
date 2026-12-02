"""小地图滚动补偿：背景模板匹配 + 黄点/背景位移解算。

为什么需要它：超大地图里小地图会滚动，**黄点不动不代表角色没动**。
只看黄点会把「背景在滚、角色其实在走」误判成撞墙，进而疯狂脱困。

算法（V4 任务书定稿，逐条对应）
==============================
1. 用 ``cv2.matchTemplate`` 做背景匹配，**不用** ``phaseCorrelate``；
2. 匹配前用 Mask 遮掉**中心黄点区域**与**外围 4px 边框**，防止干扰；
3. 方向铁律：角色向右走 -> 小地图背景向左移（``dx_bg < 0``）。
   **角色真实位移 = Δ黄点位置 − Δ背景平移量**（写死，不许改号）；
4. 匹配置信度 < 0.7（过图黑屏、弹窗）直接丢弃当前帧，**绝不累加偏移**；
   单帧偏移 < 0.5px 视为静止噪声归零；
5. 撞墙判定：黄点不动 **且** 背景也不滚，两者缺一不可。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

#: 模板匹配最低置信度；低于它整帧丢弃。
MIN_MATCH_SCORE: Final[float] = 0.7
#: 单帧偏移噪声阈值（像素）：小于它视为静止。
NOISE_PX: Final[float] = 0.5
#: 匹配时要遮掉的外围边框宽度（像素）。
BORDER_PX: Final[int] = 4
#: 中心黄点遮罩半径（像素）。
DOT_RADIUS_PX: Final[int] = 6
#: 搜索半径（像素）：模板在上一帧四周各内缩这么多，形成可滑动的搜索窗。
SEARCH_RADIUS_PX: Final[int] = 12


@dataclass(frozen=True, slots=True)
class ScrollSample:
    """一帧滚动补偿结果。"""

    #: 本帧是否被采纳（低置信度/基线帧为 False）。
    accepted: bool
    #: 模板匹配得分（0~1）。
    score: float
    #: 背景平移量（像素，右移为正）。
    bg_dx: float
    bg_dy: float
    #: 黄点位移（像素，右移为正）。
    dot_dx: float
    dot_dy: float
    #: 角色真实位移 = Δ黄点 − Δ背景。
    real_dx: float
    real_dy: float
    #: 是否卡住：黄点不动且背景不滚。
    stuck: bool
    #: 结果来源/丢弃原因（ok / baseline / low_score）。
    reason: str


class ScrollCompensator:
    """基于背景模板匹配的滚动补偿器。

    使用方式：每帧喂入**小地图裁剪图**与黄点在小地图内的坐标，
    取返回值的 ``real_dx / real_dy`` 作为角色真实位移。
    """

    def __init__(
        self,
        *,
        min_score: float = MIN_MATCH_SCORE,
        noise_px: float = NOISE_PX,
        border_px: int = BORDER_PX,
        dot_radius_px: int = DOT_RADIUS_PX,
        search_radius_px: int = SEARCH_RADIUS_PX,
    ) -> None:
        if not 0.0 <= float(min_score) <= 1.0:
            raise ValueError(f"min_score 必须落在 [0,1]：{min_score}")
        if noise_px < 0 or border_px < 0 or dot_radius_px < 0 or search_radius_px < 2:
            raise ValueError("噪声/边框/黄点半径不能为负，搜索半径至少 2px")
        self._min_score = float(min_score)
        self._noise_px = float(noise_px)
        self._border_px = int(border_px)
        self._dot_radius = int(dot_radius_px)
        self._search_radius = int(search_radius_px)
        self._prev: np.ndarray | None = None
        self._prev_dot: tuple[float, float] | None = None
        self._offset_x = 0.0
        self._offset_y = 0.0

    @property
    def offset(self) -> tuple[float, float]:
        """累计背景平移量（只统计被采纳的帧）。"""
        return (self._offset_x, self._offset_y)

    def reset(self) -> None:
        """换图/过图后调用，清空基线与累计偏移。"""
        self._prev = None
        self._prev_dot = None
        self._offset_x = 0.0
        self._offset_y = 0.0

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        """统一成 uint8 单通道（Frame 契约是 RGB，故用 RGB2GRAY）。"""
        array = np.asarray(image)
        if array.ndim == 3:
            array = cv2.cvtColor(
                np.ascontiguousarray(array, dtype=np.uint8), cv2.COLOR_RGB2GRAY
            )
        if array.ndim != 2:
            raise ValueError(f"小地图图像必须是 2D/3D 数组，实际维度：{array.ndim}")
        return np.ascontiguousarray(array, dtype=np.uint8)

    def _denoise(self, value: float) -> float:
        """单帧偏移 < 0.5px 视为静止噪声，归零。"""
        return 0.0 if abs(float(value)) < self._noise_px else float(value)

    def _build_mask(
        self, shape: tuple[int, int], dot: tuple[float, float] | None
    ) -> np.ndarray:
        """生成匹配遮罩：255=参与匹配，0=剔除（黄点 + 外围边框）。"""
        mask = np.full(shape, 255, dtype=np.uint8)
        border = self._border_px
        if border > 0:
            mask[:border, :] = 0
            mask[-border:, :] = 0
            mask[:, :border] = 0
            mask[:, -border:] = 0
        if dot is not None:
            margin = self._search_radius
            cx = int(round(dot[0])) - margin
            cy = int(round(dot[1])) - margin
            radius = self._dot_radius
            x0, x1 = max(cx - radius, 0), min(cx + radius + 1, shape[1])
            y0, y1 = max(cy - radius, 0), min(cy + radius + 1, shape[0])
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
        return mask

    def _match(self, prev: np.ndarray, cur: np.ndarray) -> tuple[float, float, float]:
        """返回 (得分, 背景 dx, 背景 dy)。背景左移时 dx 为负。"""
        margin = self._search_radius
        height, width = prev.shape
        if height <= 2 * margin + 2 or width <= 2 * margin + 2:
            raise ValueError(f"小地图尺寸 {prev.shape} 太小，无法做 {margin}px 搜索窗匹配")
        templ = prev[margin : height - margin, margin : width - margin]
        mask = self._build_mask(templ.shape, self._prev_dot)
        result = cv2.matchTemplate(cur, templ, cv2.TM_CCORR_NORMED, mask=mask)
        _, score, _, loc = cv2.minMaxLoc(result)
        return float(score), float(loc[0] - margin), float(loc[1] - margin)

    def update(
        self,
        minimap: np.ndarray,
        *,
        dot: tuple[float, float] | None = None,
    ) -> ScrollSample:
        """喂入一帧小地图与黄点坐标，返回补偿结果。"""
        cur = self._gray(minimap)
        if self._prev is None or self._prev.shape != cur.shape:
            self._prev, self._prev_dot = cur, dot
            return self._sample(False, 0.0, 0.0, 0.0, 0.0, 0.0, False, "baseline")

        score, bg_dx, bg_dy = self._match(self._prev, cur)
        # 实测：全黑帧会让 TM_CCORR_NORMED 分母为 0，得分变成 NaN。
        # NaN 与任何阈值比较都为 False，不加有限性判断就会被当成高分采纳，
        # 黑屏帧因此污染偏移（tests/test_scroll_compensator.py 已复现）。
        if not math.isfinite(score) or score < self._min_score:
            # 黑屏/弹窗：丢弃本帧，**不更新基线、不累加偏移**。
            LOGGER.warning("滚动匹配置信度 %.3f 低于 %.2f，丢弃本帧", score, self._min_score)
            return self._sample(False, score, 0.0, 0.0, 0.0, 0.0, False, "low_score")

        bg_dx, bg_dy = self._denoise(bg_dx), self._denoise(bg_dy)
        dot_dx = dot_dy = 0.0
        dot_known = dot is not None and self._prev_dot is not None
        if dot_known:
            dot_dx = self._denoise(float(dot[0]) - float(self._prev_dot[0]))
            dot_dy = self._denoise(float(dot[1]) - float(self._prev_dot[1]))

        # 方向铁律：真实位移 = Δ黄点 − Δ背景（右走时背景左移，负负得正）。
        real_dx, real_dy = dot_dx - bg_dx, dot_dy - bg_dy
        self._offset_x += bg_dx
        self._offset_y += bg_dy
        stuck = bool(
            dot_known
            and dot_dx == 0.0
            and dot_dy == 0.0
            and bg_dx == 0.0
            and bg_dy == 0.0
        )
        self._prev, self._prev_dot = cur, dot
        return self._sample(
            True, score, bg_dx, bg_dy, dot_dx, dot_dy, stuck, "ok", real_dx, real_dy
        )

    @staticmethod
    def _sample(
        accepted: bool,
        score: float,
        bg_dx: float,
        bg_dy: float,
        dot_dx: float,
        dot_dy: float,
        stuck: bool,
        reason: str,
        real_dx: float = 0.0,
        real_dy: float = 0.0,
    ) -> ScrollSample:
        return ScrollSample(
            accepted=accepted,
            score=score,
            bg_dx=bg_dx,
            bg_dy=bg_dy,
            dot_dx=dot_dx,
            dot_dy=dot_dy,
            real_dx=real_dx,
            real_dy=real_dy,
            stuck=stuck,
            reason=reason,
        )
