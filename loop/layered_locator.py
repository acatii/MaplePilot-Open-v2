"""分层解耦的角色定位编排：第一层 -> 第二层 -> 第三层。

为什么要独立成层（用户明确要求的架构）：

    原来的 self_locator 把「锁定小地图」「找角色标记」「换算世界坐标」混在一起，
    任何一环出问题都会让整条链路崩溃，而且失败原因难以定位。拆成三层后：

    | 层 | 职责 | 归属 | 失败表现 |
    | --- | --- | --- | --- |
    | 第一层 | 锁定小地图 UI 窗口 BBox | perception | MinimapFrameNotFound |
    | 第二层 | 角色标记质心 (px, py) | perception | SelfMarkerNotFound |
    | 第三层 | 像素 -> 世界坐标 | spatial | NotCalibratedError |

    本模块只做**编排**：它属于 loop（允许同时依赖 perception 与 spatial），
    因为架构硬约束禁止 perception 依赖 spatial、也禁止 spatial 依赖 perception。

坐标转换是**保留**的（用户明确要求）：第一/二层跑通后，第三层照常把像素
换算成 world 坐标，供决策层使用。未标定时第三层显式拒绝，绝不猜坐标。
"""

from __future__ import annotations

from capture.provider import Frame
from perception.self_locator import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARKER_AREA,
    MarkerFix,
    MinimapLock,
    MinimapPipeline,
    SelfLocator,
    SelfLocatorError,
    SelfPosition,
)
from spatial.coordinate import Coordinate
from spatial.coordinate_stage import CoordinateStage, default_coordinate_stage
from spatial.minimap_map import MinimapToWorldMapper


class LayeredLocatorError(SelfLocatorError):
    """分层定位编排的错误。"""


class LayeredSelfLocator:
    """**分层解耦的角色定位器**：第一层 -> 第二层 -> 第三层。

    这是对用户要求的直接实现：把「锁定小地图」与「找角色标记」与「换算世界坐标」
    彻底拆开，任何一层失败都不影响其他层的可测试性与可替换性：

    ```text
    帧 --[第一层: 白框]--> MinimapLock --[第二层: 质心]--> MarkerFix
                                                            |
                                    [第三层: 仿射换算] <----+
                                                            v
                                                       Coordinate(map)
    ```

    第三层通过 ``mapper`` 注入：未标定时传 ``UncalibratedMinimapMapper()``
    （或省略，默认未标定），此时第一/二层照常跑通，只有 ``locate`` 会拒绝换算。
    这正是用户当前阶段要的验收状态：先稳定输出 BBox 与 (px, py)。
    """

    def __init__(
        self,
        *,
        mapper: MinimapToWorldMapper | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        min_marker_area: int = DEFAULT_MIN_MARKER_AREA,
        fallback_to_structure: bool = True,
        manual_window: tuple[int, int, int, int] | None = None,
    ) -> None:
        if mapper is not None and not isinstance(mapper, MinimapToWorldMapper):
            raise LayeredLocatorError(
                f"mapper 必须是 MinimapToWorldMapper，实际：{type(mapper).__name__}"
            )
        self._pipeline = MinimapPipeline(
            min_confidence=min_confidence,
            min_marker_area=min_marker_area,
            fallback_to_structure=fallback_to_structure,
            manual_window=manual_window,
        )
        self._coordinate = (
            default_coordinate_stage() if mapper is None else CoordinateStage(mapper)
        )

    @property
    def pipeline(self) -> MinimapPipeline:
        """第一层 + 第二层（像素侧）。"""
        return self._pipeline

    @property
    def coordinate_stage(self) -> CoordinateStage:
        """第三层（坐标侧）。"""
        return self._coordinate

    @property
    def calibrated(self) -> bool:
        """第三层是否已标定。"""
        return self._coordinate.calibrated

    @property
    def last_lock(self) -> MinimapLock | None:
        """上一帧锁定的窗口。"""
        return self._pipeline.last_lock

    def reset_tracking(self) -> None:
        """清空历史（换地图/重新标定后调用）。"""
        self._pipeline.reset()

    def lock_minimap(self, frame: Frame) -> MinimapLock:
        """只跑第一层：锁定小地图窗口（不找标记、不换算）。"""
        return self._pipeline.lock(frame)

    def locate_marker(self, frame: Frame) -> MarkerFix:
        """跑第一层 + 第二层：拿到角色标记质心（**不换算世界坐标**）。

        这正是用户当前阶段要的验收输出：稳定的「小地图 BBox」+「角色 (px, py)」。
        """
        return self._pipeline.locate(frame)

    def locate(self, frame: Frame) -> Coordinate:
        """跑完三层，返回世界坐标；未标定时抛 ``NotCalibratedError``。"""
        fix = self._pipeline.locate(frame)
        return self._coordinate.to_world(fix)

    def __str__(self) -> str:
        return (
            f"LayeredSelfLocator(pipeline={self._pipeline}, "
            f"coordinate={self._coordinate})"
        )



class LayeredSelfLocatorAdapter:
    """把 LayeredSelfLocator 适配成 runner 所需的最小接口。

    统一接口约定（接线后的唯一契约）：

        locate(frame) -> SelfPosition

    - 像素侧由 LayeredSelfLocator 的「第一层白框 + 第二层质心」产出；
    - world 坐标由 runner 注入的 mapper 统一换算（self._mapper），
      避免适配器与 runner 各持一套换算、出现两套真值。

    保留 diagnose_minimap，委托给构造时注入的 SelfLocator（旧链路），
    仅用于失败诊断，不参与定位。
    """

    def __init__(
        self,
        locator: LayeredSelfLocator,
        *,
        diagnostic_locator: SelfLocator | None = None,
    ) -> None:
        if not isinstance(locator, LayeredSelfLocator):
            raise LayeredLocatorError(
                f"locator 必须是 LayeredSelfLocator，实际：{type(locator).__name__}"
            )
        if diagnostic_locator is not None and not isinstance(diagnostic_locator, SelfLocator):
            raise LayeredLocatorError(
                "diagnostic_locator 必须是 SelfLocator 或 None，"
                f"实际：{type(diagnostic_locator).__name__}"
            )
        self._locator = locator
        self._diagnostic = diagnostic_locator

    @property
    def layered(self) -> LayeredSelfLocator:
        """被适配的分层定位器。"""
        return self._locator

    @property
    def pipeline(self) -> MinimapPipeline:
        """第一层 + 第二层（像素侧）。"""
        return self._locator.pipeline

    @property
    def calibrated(self) -> bool:
        """第三层是否已标定（仅用于展示，world 由 runner mapper 算）。"""
        return self._locator.calibrated

    @property
    def last_lock(self) -> MinimapLock | None:
        """上一帧锁定的窗口。"""
        return self._locator.last_lock

    def reset_tracking(self) -> None:
        """清空历史（换地图/重新标定后调用）。"""
        self._locator.reset_tracking()

    def locate(self, frame: Frame) -> SelfPosition:
        """跑第一层 + 第二层，返回与旧 SelfLocator 同构的 SelfPosition。"""
        fix = self._locator.locate_marker(frame)
        return SelfPosition(
            minimap_x=fix.px,
            minimap_y=fix.py,
            minimap=fix.content,
            confidence=fix.confidence,
            source=fix.source,
            dot_area=fix.area,
            dot_bbox=fix.bbox,
        )

    def diagnose_minimap(self, frame: Frame):
        """失败诊断：委托给注入的 SelfLocator（不参与定位）。"""
        if self._diagnostic is None:
            raise LayeredLocatorError(
                "未注入 diagnostic_locator，无法诊断小地图（适配器只负责定位）"
            )
        return self._diagnostic.diagnose_minimap(frame)

    def __str__(self) -> str:
        return (
            "LayeredSelfLocatorAdapter(chain='白框 -> 质心 -> runner.mapper', "
            f"pipeline={self._locator.pipeline})"
        )

__all__ = [
    "LayeredLocatorError",
    "LayeredSelfLocator",
]