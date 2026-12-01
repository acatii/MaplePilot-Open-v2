"""多模态定位融合（接口层，暂不实现主视口检测）。

背景
====
当前定位只有一条腿：小地图黄点。它的特性是

- **低频**（小地图量化步长 15.85 world px，要走好几帧才跨一格）；
- **绝对**（给的是整张地图的 world 坐标，不随镜头滚动）；
- **抗漂移**（有绝对基准）。

主视口角色检测则是另一条腿：

- **高频**（每帧都能测，屏幕像素级）；
- **相对**（给的是屏幕坐标，随镜头滚动）；
- **会漂移**（无绝对基准）。

**融合公式**（总监给的，我补了缩放项）::

    world_x = minimap_world_x + (char_screen_x - screen_center_x) * px_to_world_scale

为什么需要 `px_to_world_scale`：主视口坐标单位是**屏幕像素**，
world 坐标单位是**地图像素**，两者不一定 1:1（窗口缩放时会变）。

本模块的定位
============
**只定义接口，不实现任何检测。** 理由（总监明确要求）：

1. 主视口检测需要真实截图样本才能标定，现在没有；
2. 接口先定下来，未来实现时不动调用方；
3. **不注入任何 ViewportSource 时，行为与现在完全一致**（零风险）。

设计要点
========
- `ViewportSource` 用 `Protocol`，返回 `None` 表示"这一帧没采到"；
- `MultimodalFusion.fuse()` 在 `viewport is None` 时**原样返回**小地图坐标；
- 融合结果始终带 `system="map"`（硬约束 3）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from .coordinate import SYSTEM_MAP, Coordinate

#: 主视口采样来源标识。
SOURCE_NAMEPLATE: Final[str] = "nameplate"
SOURCE_TEMPLATE: Final[str] = "template"
SOURCE_MOTION: Final[str] = "motion"


class FusionError(ValueError):
    """融合参数或坐标非法。"""


@dataclass(frozen=True, slots=True)
class ViewportSample:
    """主视口的一次采样（**屏幕相对**坐标，单位：屏幕像素）。

    注意：这里的 x/y 是**屏幕像素**，不是 world 坐标。
    它随镜头滚动而变，不能单独用来判断"在地图哪里"。
    """

    #: 角色在屏幕上的 X（像素，原点在窗口左上角）。
    char_screen_x: float
    #: 角色在屏幕上的 Y（像素）。
    char_screen_y: float
    #: 这次采样的置信度（0~1）。
    confidence: float = 1.0
    #: 采样来源（`nameplate` / `template` / `motion`）。
    source: str = SOURCE_TEMPLATE

    def __post_init__(self) -> None:
        for name in ("char_screen_x", "char_screen_y", "confidence"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise FusionError(f"ViewportSample.{name} 必须是有限数值")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise FusionError(f"ViewportSample.confidence 必须落在 [0,1]：{self.confidence}")


@dataclass(frozen=True, slots=True)
class ViewportCalibration:
    """主视口 -> world 的标定参数。

    两个参数都必须实测：

    - `px_to_world_scale`：1 屏幕像素等于多少 world 像素。窗口 1:1 渲染时为 1.0；
    - `screen_center_x`：角色静止在画面正中时，角色中心对应的屏幕 X。
    """

    #: 1 屏幕像素 = 多少 world 像素。
    px_to_world_scale: float = 1.0
    #: 屏幕中心 X（像素）。
    screen_center_x: float = 640.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.px_to_world_scale)):
            raise FusionError("ViewportCalibration.px_to_world_scale 必须是有限数值")
        if float(self.px_to_world_scale) <= 0.0:
            raise FusionError(
                f"ViewportCalibration.px_to_world_scale 必须为正：{self.px_to_world_scale}"
            )
        if not math.isfinite(float(self.screen_center_x)):
            raise FusionError("ViewportCalibration.screen_center_x 必须是有限数值")


@runtime_checkable
class ViewportSource(Protocol):
    """主视口采样器契约。

    **当前没有任何实现。** 未来可以基于名字牌检测、模板匹配或帧间运动实现。

    返回 `None` 表示"这一帧没采到"，调用方必须能接受。
    """

    def sample(self, frame: object) -> ViewportSample | None:
        """从一帧里采样角色屏幕坐标；采不到返回 None。"""
        ...


@dataclass(frozen=True, slots=True)
class FusedPosition:
    """融合后的定位结果。"""

    #: 融合后的 world 坐标（带 `system="map"`）。
    world: Coordinate
    #: 小地图给的绝对坐标（未融合）。
    minimap_world: Coordinate
    #: 主视口相对位移（world 单位）；未融合时为 0。
    viewport_offset: float = 0.0
    #: 是否真的用了主视口数据。
    used_viewport: bool = False
    #: 数据来源说明（审计用）。
    source: str = "minimap"


class MultimodalFusion:
    """把小地图绝对坐标与主视口相对位移融合。

    设计原则：**默认透传**。没有主视口数据时，输出与输入完全相同，
    保证现有行为零变化。
    """

    def __init__(self, *, min_confidence: float = 0.5) -> None:
        if not 0.0 <= float(min_confidence) <= 1.0:
            raise FusionError(f"min_confidence 必须落在 [0,1]：{min_confidence}")
        self._min_confidence = float(min_confidence)

    @property
    def min_confidence(self) -> float:
        """接受主视口采样的最低置信度。"""
        return self._min_confidence

    def fuse(
        self,
        minimap_world: Coordinate,
        viewport: ViewportSample | None,
        calibration: ViewportCalibration | None = None,
    ) -> FusedPosition:
        """融合定位。

        参数
        ----
        minimap_world: 小地图换算出的 world 坐标（**必须带 system="map"**）。
        viewport: 主视口采样；`None` 表示这一帧没有，直接透传。
        calibration: 主视口标定；`viewport` 非 None 时必须提供。

        返回
        ----
        FusedPosition。`used_viewport=False` 时 `world` 与 `minimap_world` 相等。
        """
        if not isinstance(minimap_world, Coordinate):
            raise FusionError(
                f"minimap_world 必须是 Coordinate，实际：{type(minimap_world).__name__}"
            )
        if minimap_world.system != SYSTEM_MAP:
            raise FusionError(
                f"minimap_world 必须是 map 坐标系，实际：{minimap_world.system!r}"
            )

        # 没有主视口数据，或置信度不够 -> 原样透传。
        if viewport is None or viewport.confidence < self._min_confidence:
            return FusedPosition(
                world=minimap_world,
                minimap_world=minimap_world,
                viewport_offset=0.0,
                used_viewport=False,
                source="minimap",
            )

        if calibration is None:
            raise FusionError("使用主视口数据时必须提供 ViewportCalibration")

        offset_world = (
            float(viewport.char_screen_x) - float(calibration.screen_center_x)
        ) * float(calibration.px_to_world_scale)

        fused_x = int(round(float(minimap_world.x) + offset_world))
        return FusedPosition(
            world=Coordinate(x=fused_x, y=minimap_world.y, system=SYSTEM_MAP),
            minimap_world=minimap_world,
            viewport_offset=offset_world,
            used_viewport=True,
            source=f"minimap+{viewport.source}",
        )
