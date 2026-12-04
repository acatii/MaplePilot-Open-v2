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

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用，避免运行时循环导入
    from capture.provider import Frame, Roi
    from input.key_state import KeyStateManager

LOGGER = logging.getLogger(__name__)

#: 近白判定的像素阈值。
WHITE_THRESHOLD: int = 230

#: 白边覆盖率下限。
MIN_BORDER_RATIO: float = 0.5

#: 低血与危险血线。
LOW_HP_RATIO: float = 0.45
CRITICAL_HP_RATIO: float = 0.2

#: 白边连续失败多少帧后判定血条不可信。
# TODO(2B): 连续帧数与白边阈值本轮写死，后续挪到配置层统一管理。
BORDER_FAIL_STREAK: int = 3

#: 喝药按键的脉冲时长（秒）。
DEFAULT_POTION_TAP_SECONDS: float = 0.05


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


@dataclass(frozen=True, slots=True)
class SurvivalAction:
    """一帧保命检查的结论。"""

    drink: bool
    needs_relocalize: bool
    reason: str
    hp_ratio: float | None = None

    @property
    def triggered(self) -> bool:
        """是否触发了抢占（喝药或要求重新定位）。"""
        return self.drink or self.needs_relocalize


class SurvivalGuard:
    """把「血条自检 + 低血喝药」串成每帧一次检查。

    设计边界
    ========
    - **未注入 ``hp_reader`` 时整体安全跳过**：``check()`` 直接返回 None，
      绝不猜血量、绝不按键。
    - **未注入血条 ROI / 裁剪器时跳过白边校验**：白边判据只对血条 ROI 有意义，
      拿整帧去跑会把"整帧边缘不是白色"误判成血条被挡。跳过时视为可信。
    - 白边连续失败 ``border_fail_streak``（默认 3）帧才要求重新定位，
      避免单帧抖动导致主循环反复停顿。
    - 触发喝药或重新定位前，**必须先经 KeyStateManager 释放方向键**，
      再执行动作，禁止边按方向键边盲喝。
    """

    def __init__(
        self,
        monitor: HealthMonitor,
        *,
        hp_reader: Callable[[Frame], float | None] | None = None,
        hp_roi: Roi | None = None,
        hp_cropper: Callable[[Frame], np.ndarray] | None = None,
        key_state: KeyStateManager | None = None,
        potion_semantic: str = "potion_hp",
        potion_tap_seconds: float = DEFAULT_POTION_TAP_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        border_fail_streak: int = BORDER_FAIL_STREAK,
    ) -> None:
        if border_fail_streak < 1:
            raise ValueError(f"border_fail_streak 必须 >= 1：{border_fail_streak}")
        if potion_tap_seconds < 0.0:
            raise ValueError(f"potion_tap_seconds 不能为负：{potion_tap_seconds}")
        if not callable(sleep):
            raise ValueError("sleep 必须可调用")
        self._monitor = monitor
        self._hp_reader = hp_reader
        self._hp_roi = hp_roi
        self._hp_cropper = hp_cropper
        self._key_state = key_state
        self._potion_semantic = potion_semantic
        self._potion_tap_seconds = float(potion_tap_seconds)
        self._sleep = sleep
        self._streak_limit = int(border_fail_streak)
        self._border_fail_streak = 0

    @property
    def enabled(self) -> bool:
        """是否具备保命检查能力（注入了 hp_reader 才启用）。"""
        return self._hp_reader is not None

    @property
    def border_fail_streak(self) -> int:
        """当前连续白边失败帧数（诊断用）。"""
        return self._border_fail_streak

    def check(
        self, frame: Frame | None, *, hp_ratio: float | None = None
    ) -> SurvivalAction | None:
        """检查一帧血量并返回动作；未启用或读数不可用时返回 None。

        ``hp_ratio`` 已由调用方（主循环同一帧）读过时直接传入，
        保证**一帧只读一次血条**。
        """
        if self._hp_reader is None and hp_ratio is None:
            return None
        if hp_ratio is None:
            if frame is None:
                return None
            try:
                hp_ratio = self._hp_reader(frame)  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - 读数失败不能拖垮主循环
                LOGGER.warning("血条读取失败，跳过本帧保命检查：%s", exc)
                return None
        if hp_ratio is None:
            return None
        if not 0.0 <= float(hp_ratio) <= 1.0:
            LOGGER.warning("血条读数越界（%s），跳过本帧保命检查", hp_ratio)
            return None

        bar_ok = self._border_ok(frame)
        decision = self._monitor.decide(float(hp_ratio), bar_ok=bar_ok)
        action = SurvivalAction(
            drink=decision.drink,
            needs_relocalize=decision.needs_relocalize,
            reason=decision.reason,
            hp_ratio=float(hp_ratio),
        )
        if action.triggered:
            self._preempt(action)
        return action

    # ---------- 内部 ----------

    def _border_ok(self, frame: Frame | None) -> bool:
        """白边自检；未注入 ROI/裁剪器时跳过并视为可信。"""
        cropped = self._cropped_bar(frame)
        if cropped is None:
            self._border_fail_streak = 0
            return True
        result = check_white_border(cropped)
        if result.ok:
            self._border_fail_streak = 0
            return True
        self._border_fail_streak += 1
        # 连续失败达到阈值才判"血条不可信"，前两帧容错。
        return self._border_fail_streak < self._streak_limit

    def _cropped_bar(self, frame: Frame | None) -> np.ndarray | None:
        """截出血条 ROI；没有任何裁剪来源时返回 None。"""
        if self._hp_cropper is not None:
            if frame is None:
                return None
            try:
                return np.asarray(self._hp_cropper(frame))
            except Exception as exc:  # noqa: BLE001 - 裁剪失败按"无 ROI"跳过
                LOGGER.warning("血条裁剪失败，本帧跳过白边校验：%s", exc)
                return None
        if self._hp_roi is not None:
            if frame is None:
                return None
            try:
                return np.asarray(frame.crop(self._hp_roi).data)
            except Exception as exc:  # noqa: BLE001 - ROI 越界等按"无 ROI"跳过
                LOGGER.warning("血条 ROI 裁剪失败，本帧跳过白边校验：%s", exc)
                return None
        return None

    def _preempt(self, action: SurvivalAction) -> None:
        """抢占动作：先释放方向键，再喝药（如果需要）。"""
        if self._key_state is None:
            return
        # 第一步永远是释放所有方向键——绝不能边按方向键边盲喝。
        self._key_state.sync(set())
        if not action.drink:
            LOGGER.warning("保命层要求重新定位（%s），已释放方向键", action.reason)
            return
        self._key_state.sync({self._potion_semantic})
        try:
            self._sleep(self._potion_tap_seconds)
        finally:
            self._key_state.sync(set())
        LOGGER.warning("保命层触发喝药（%s，hp=%s）", action.reason, action.hp_ratio)
