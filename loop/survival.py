"""血条自检与低血喝药。

白边自检
========
血条 ROI 的外框是纯白细线。只要这条白边存在，说明 UI 没有被挡住、
窗口没有偏移，读到的血量才可信。白边占比不足时判定「血条不可信」，
先要求重新定位，而不是盲目喝药或继续打怪。

低血 0 延迟
===========
一旦血量低于阈值，决策必须当帧返回、立即执行喝药，不允许再等一帧
「确认一下」。多等一帧就可能多挨一次攻击。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: 近白判定的像素阈值。
WHITE_THRESHOLD: int = 230

#: 白边覆盖率下限。
MIN_BORDER_RATIO: float = 0.5

#: 低血与危险血线。
LOW_HP_RATIO: float = 0.45
CRITICAL_HP_RATIO: float = 0.2


@dataclass(frozen=True, slots=True)
class BarCheck:
    """血条 ROI 自检结果。"""

    ok: bool
    border_ratio: float
    reason: str


@dataclass(frozen=True, slots=True)
class PotionDecision:
    """喝药决策；``delay_seconds`` 为 0 表示当帧执行。"""

    drink: bool
    delay_seconds: float
    reason: str
    needs_relocalize: bool = False


def check_white_border(
    frame: np.ndarray,
    *,
    border_px: int = 2,
    white_threshold: int = WHITE_THRESHOLD,
    min_ratio: float = MIN_BORDER_RATIO,
) -> BarCheck:
    """检查 ROI 四周白边覆盖率。

    ``frame`` 可以是 HxWx3 彩色图或 HxW 灰度图。返回的 ``border_ratio``
    是四条边近白像素占边框总像素的比例。
    """
    if frame.size == 0:
        return BarCheck(ok=False, border_ratio=0.0, reason="empty")
    if border_px <= 0:
        raise ValueError(f"border_px 必须为正：{border_px}")

    array = np.asarray(frame)
    if array.ndim not in (2, 3):
        raise ValueError(f"frame 维度必须是 2 或 3：{array.shape}")
    height, width = array.shape[:2]
    if height <= 2 * border_px or width <= 2 * border_px:
        return BarCheck(ok=False, border_ratio=0.0, reason="too_small")

    if array.ndim == 3:
        near_white = np.all(array >= white_threshold, axis=2)
    else:
        near_white = array >= white_threshold

    border = np.concatenate(
        [
            near_white[:border_px, :].ravel(),
            near_white[-border_px:, :].ravel(),
            near_white[:, :border_px].ravel(),
            near_white[:, -border_px:].ravel(),
        ]
    )
    ratio = float(border.mean())
    if ratio < min_ratio:
        return BarCheck(ok=False, border_ratio=ratio, reason="border_missing")
    return BarCheck(ok=True, border_ratio=ratio, reason="ok")


class HealthMonitor:
    """根据血条比例给出喝药决策。"""

    def __init__(
        self,
        *,
        low_ratio: float = LOW_HP_RATIO,
        critical_ratio: float = CRITICAL_HP_RATIO,
    ) -> None:
        if not 0.0 < critical_ratio <= low_ratio <= 1.0:
            raise ValueError(
                f"血线必须满足 0 < critical <= low <= 1：{critical_ratio}, {low_ratio}"
            )
        self._low = low_ratio
        self._critical = critical_ratio

    @property
    def low_ratio(self) -> float:
        """低血阈值。"""
        return self._low

    @property
    def critical_ratio(self) -> float:
        """危险血线。"""
        return self._critical

    def decide(
        self,
        hp_ratio: float,
        *,
        bar_ok: bool = True,
        potion_available: bool = True,
    ) -> PotionDecision:
        """返回当帧喝药决策。"""
        if not 0.0 <= hp_ratio <= 1.0:
            raise ValueError(f"血量比例必须落在 [0, 1]：{hp_ratio}")
        if not bar_ok:
            return PotionDecision(
                drink=False,
                delay_seconds=0.0,
                reason="bar_unreliable",
                needs_relocalize=True,
            )
        if hp_ratio <= self._critical:
            return PotionDecision(
                drink=potion_available,
                delay_seconds=0.0,
                reason="critical" if potion_available else "critical_no_potion",
            )
        if hp_ratio <= self._low:
            return PotionDecision(
                drink=potion_available,
                delay_seconds=0.0,
                reason="low" if potion_available else "low_no_potion",
            )
        return PotionDecision(drink=False, delay_seconds=0.0, reason="healthy")
