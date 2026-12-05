"""滚动感知定位器（2A-2）：极薄包装 ``locator`` + ``ScrollCompensator``。

定位在整条链路里的位置
======================
``locator``（如 ``MinimapPipeline`` / ``SelfLocator``）负责「本帧小地图内容区 ROI +
黄点在 ROI 内坐标」；``ScrollCompensator`` 负责「背景位移 vs 黄点位移」的解算。
本模块只做**编排 + 计时信号**，不重写任何一方的算法。

三条硬边界（顾问定稿，逐条对应）
================================
1. ``stuck`` 只作「视觉静止」**透传**：单帧 ``stuck=True`` 绝不当作撞墙触发脱困。
   真正撞墙由下游结合「正在下发移动按键意图 + 连续多帧位移停滞」拍板，本模块不做。
2. **连续**低置信（``score < low_score``）累计达到 ``pause_after_s`` 才置 ``safe_pause``；
   单帧 ``accepted=False`` 绝不触发停顿。``safe_pause=True`` 时下游必须不按键。
3. 单帧 ``accepted=False`` 时 ``real_dx`` 已由 compensator 归零，下游跳过该帧位移累加、
   保持上一帧有效坐标即可（本模块不替下游改坐标）。

基线刷新（reset 设计）
=====================
丢帧期 compensator **不更新** ``_prev`` 基线；若遮挡/低置信持续到角色跑出
``SEARCH_RADIUS_PX``，旧基线会再也匹配不上。因此：

- 进入安全停顿的**瞬间**调用一次 ``ScrollCompensator.reset()`` 刷新基线
  （对应「长时间安全停顿后刷新」）；
- 刷新后，恢复期的第一帧成为新基线、第二帧即可重新匹配
  （对应「恢复高置信重连时刷新」）。
- 另提供公开 ``reset()`` 供换图/重新框选时手动清空。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from capture.provider import Frame
from perception.scroll_compensator import ScrollCompensator, ScrollSample
from perception.self_locator import MinimapRoi

LOGGER = logging.getLogger(__name__)

#: 判定「低置信」的匹配得分阈值；低于它视为本帧不可信。
DEFAULT_LOW_SCORE: Final[float] = 0.7
#: 连续低置信多久（秒）才进入安全停顿；任务书要求落在 [1.5, 2.0]。
DEFAULT_PAUSE_AFTER_S: Final[float] = 1.75


class ScrollLocatorError(RuntimeError):
    """滚动感知定位器的参数/接口错误。"""


@dataclass(frozen=True, slots=True)
class ScrollLocateResult:
    """一帧的滚动感知定位结果（视觉信号，不做决策）。"""

    #: 原始 locator 输出，透传给下游（MarkerFix 或 SelfPosition）。
    position: object
    #: 本帧使用的小地图内容区 ROI（裁切来源）。
    minimap: MinimapRoi
    #: 黄点在内容区内的坐标。
    dot: tuple[float, float]
    #: 本帧是否被 compensator 采纳（baseline/低分帧为 False）。
    accepted: bool
    #: 背景匹配得分（0~1；baseline/低分帧可能为 0 或 NaN 归一化后的结果）。
    score: float
    #: 背景平移量 / 黄点位移 / 真实位移（像素，右移为正）。
    bg_dx: float
    dot_dx: float
    real_dx: float
    #: 视觉静止信号（**仅透传**，不等于撞墙）。
    stuck: bool
    #: 连续低置信超时后的安全停顿信号：True 时下游必须不按键。
    safe_pause: bool
    #: 解算来源/丢弃原因（ok / baseline / low_score）。
    reason: str
    #: 定位置信度（来自 locator；perception 输出必须带 confidence）。
    confidence: float
    #: 结果来源（带 scroll 标记，便于审计）。
    source: str


def _unwrap_locate(result: object) -> tuple[MinimapRoi, float, float, float, str]:
    """把 locator 输出统一成 (内容区 ROI, px, py, confidence, source)。

    兼容两种既有返回：
    - ``MarkerFix``（``MinimapPipeline.locate`` / ``LayeredSelfLocator.locate_marker``）：
      ``content / px / py``；
    - ``SelfPosition``（``SelfLocator.locate``）：``minimap / minimap_x / minimap_y``。
    """
    if hasattr(result, "content") and hasattr(result, "px") and hasattr(result, "py"):
        return (
            result.content,
            float(result.px),
            float(result.py),
            float(result.confidence),
            str(result.source),
        )
    if hasattr(result, "minimap") and hasattr(result, "minimap_x") and hasattr(result, "minimap_y"):
        return (
            result.minimap,
            float(result.minimap_x),
            float(result.minimap_y),
            float(result.confidence),
            str(result.source),
        )
    raise ScrollLocatorError(
        "locator 输出必须是 MarkerFix 或 SelfPosition，"
        f"实际：{type(result).__name__}"
    )


class ScrollAwareLocator:
    """把 locator 包一层滚动补偿 + 安全停顿信号（极薄，不做决策）。

    使用方式：每帧 ``locate(frame)``；读返回值的 ``real_dx`` 作为角色真实位移，
    ``safe_pause`` 为 True 时下游不得按键，``accepted`` 为 False 时下游跳过累加。
    """

    def __init__(
        self,
        locator: object,
        *,
        compensator: ScrollCompensator | None = None,
        low_score: float = DEFAULT_LOW_SCORE,
        pause_after_s: float = DEFAULT_PAUSE_AFTER_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not hasattr(locator, "locate") or not callable(locator.locate):
            raise ScrollLocatorError(
                "locator 必须实现 locate(frame) 接口，"
                f"实际：{type(locator).__name__}"
            )
        if not 0.0 <= float(low_score) <= 1.0:
            raise ScrollLocatorError(f"low_score 必须落在 [0,1]：{low_score}")
        if float(pause_after_s) <= 0.0:
            raise ScrollLocatorError(f"pause_after_s 必须为正：{pause_after_s}")
        self._locator = locator
        self._compensator = ScrollCompensator() if compensator is None else compensator
        if not isinstance(self._compensator, ScrollCompensator):
            raise ScrollLocatorError(
                "compensator 必须是 ScrollCompensator，"
                f"实际：{type(self._compensator).__name__}"
            )
        self._low_score = float(low_score)
        self._pause_after_s = float(pause_after_s)
        self._clock = clock
        # 上一次「被采纳」的时刻：启动即置为当前，避免首帧 baseline 就误判停顿。
        self._last_good_at = float(clock())
        self._paused = False

    @property
    def compensator(self) -> ScrollCompensator:
        """被包装的滚动补偿器（供诊断/回放读取累计偏移）。"""
        return self._compensator

    @property
    def paused(self) -> bool:
        """当前是否处于安全停顿。"""
        return self._paused

    @property
    def offset(self) -> tuple[float, float]:
        """累计背景平移量（只统计被采纳的帧）。"""
        return self._compensator.offset

    def reset(self) -> None:
        """清空基线/累计偏移并解除停顿（换地图、重新框选后调用）。"""
        self._compensator.reset()
        self._paused = False
        self._last_good_at = float(self._clock())

    def locate(self, frame: Frame) -> ScrollLocateResult:
        """定位 + 滚动补偿 + 安全停顿判定（不抛补偿异常，定位异常照常上抛）。"""
        result = self._locator.locate(frame)
        minimap, px, py, confidence, source = _unwrap_locate(result)

        # 裁切来源 = locator 返回的内容区 ROI（注入的 manual_window 即为此框）。
        patch = minimap.crop(frame).data
        sample: ScrollSample = self._compensator.update(patch, dot=(px, py))

        now = float(self._clock())
        if sample.accepted:
            self._last_good_at = now
            self._paused = False
        elif not self._paused and (now - self._last_good_at) >= self._pause_after_s:
            # 只有「连续」低置信达到阈值才进入停顿；单帧 accepted=False 不走这里。
            self._paused = True
            # 停顿瞬间刷新基线：旧 _prev 已过期，防恢复后匹配不上（reset 设计）。
            self._compensator.reset()
            LOGGER.warning(
                "滚动匹配置信度连续 %.2fs 低于 %.2f，进入安全停顿并刷新基线",
                now - self._last_good_at,
                self._low_score,
            )

        return ScrollLocateResult(
            position=result,
            minimap=minimap,
            dot=(px, py),
            accepted=sample.accepted,
            score=sample.score,
            bg_dx=sample.bg_dx,
            dot_dx=sample.dot_dx,
            real_dx=sample.real_dx,
            stuck=sample.stuck,
            safe_pause=self._paused,
            reason=sample.reason,
            confidence=confidence,
            source=f"scroll_aware[{source}]",
        )

    def __str__(self) -> str:
        return (
            f"ScrollAwareLocator(low_score={self._low_score:.2f}, "
            f"pause_after_s={self._pause_after_s:.2f}, paused={self._paused}, "
            f"locator={type(self._locator).__name__})"
        )


__all__ = [
    "DEFAULT_LOW_SCORE",
    "DEFAULT_PAUSE_AFTER_S",
    "ScrollAwareLocator",
    "ScrollLocateResult",
    "ScrollLocatorError",
]
