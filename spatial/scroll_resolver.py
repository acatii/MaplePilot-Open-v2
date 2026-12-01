"""卷轴逆解：求当前小地图可视窗口在完整画布中的偏移。

问题
====
大地图（如废弃都市 6137x799、魔法密林 2211x6757）远超小地图窗口，
游戏只显示地图的一个局部。此时::

    world_x = origin_x + pixel_x * scale_x

会把"窗口内位置"当成"画布内位置"，坐标持续偏小，误差可达数千 world px。

正确公式（QQ `小地图显示不全情况的世界坐标转换伪代码.md:209-219`）::

    canvas_x = offset_x + local_x
    world_x  = canvas_x * scale_x - center_x

**关键就是 `offset_x` / `offset_y`。**

两套求解方案
============
1. **模板匹配**（精度高）：把当前窗口在完整画布灰度图上做 `matchTemplate`。
   **前提：必须有完整画布 PNG**。
2. **几何兜底**（精度低）：按黄点在窗口中的相对位置推算卷轴。

实测发现
========
`${MAPLEPILOT_REFERENCE_ROOT}\\QQ\\maps_json` 里 `120000100/200/300`、`101000100/101/101020000`
**全部没有 `canvas` 字段**（实测确认）。

所以当前只能走几何兜底；模板匹配作为将来接口保留。

本文件状态
==========
**骨架 + 几何兜底已实现，模板匹配待真实画布数据。**

按总监要求先建文件，等截图样本到位再补模板匹配实现与回归测试。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

import numpy as np

LOGGER = logging.getLogger(__name__)

#: 判定"窗口小于画布"的容差（像素）。小于此差值不算卷轴。
SCROLL_TOLERANCE_PX: Final[int] = 5

#: 几何兜底的中央死区比例：黄点落在窗口中间这个比例内时做线性插值。
DEFAULT_DEAD_ZONE_RATIO: Final[float] = 0.10


class ScrollResolverError(ValueError):
    """卷轴求解参数非法。"""


@dataclass(frozen=True, slots=True)
class ScrollOffset:
    """当前可视窗口在完整画布中的左上角偏移。"""

    offset_x: float
    offset_y: float
    #: 求解方式（`template` / `geometry` / `none`）。
    method: str = "none"
    #: 置信度（0~1）。几何兜底给较低值。
    confidence: float = 0.0

    @property
    def is_scrolled(self) -> bool:
        """是否发生了卷轴（偏移不为零）。"""
        return abs(self.offset_x) > 1e-9 or abs(self.offset_y) > 1e-9


@dataclass(frozen=True, slots=True)
class CanvasGeometry:
    """画布与可视窗口的几何关系。"""

    #: 完整画布尺寸（像素）。
    canvas_w: int
    canvas_h: int
    #: 当前可视窗口尺寸（像素）。
    visible_w: int
    visible_h: int

    def __post_init__(self) -> None:
        for name in ("canvas_w", "canvas_h", "visible_w", "visible_h"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ScrollResolverError(f"CanvasGeometry.{name} 必须是整数")
            if value <= 0:
                raise ScrollResolverError(f"CanvasGeometry.{name} 必须为正：{value}")

    @property
    def scrolls_horizontally(self) -> bool:
        """横向是否需要卷轴。"""
        return self.canvas_w > self.visible_w + SCROLL_TOLERANCE_PX

    @property
    def scrolls_vertically(self) -> bool:
        """纵向是否需要卷轴。"""
        return self.canvas_h > self.visible_h + SCROLL_TOLERANCE_PX

    @property
    def max_offset_x(self) -> float:
        """横向最大偏移。"""
        return max(0.0, float(self.canvas_w - self.visible_w))

    @property
    def max_offset_y(self) -> float:
        """纵向最大偏移。"""
        return max(0.0, float(self.canvas_h - self.visible_h))


class ScrollOffsetResolver:
    """求当前窗口在完整画布中的偏移。"""

    def __init__(self, *, dead_zone_ratio: float = DEFAULT_DEAD_ZONE_RATIO) -> None:
        if not 0.0 <= float(dead_zone_ratio) < 0.5:
            raise ScrollResolverError(
                f"dead_zone_ratio 必须落在 [0, 0.5)：{dead_zone_ratio}"
            )
        self._dead_zone_ratio = float(dead_zone_ratio)

    # ------------------------------------------------------------------ 几何兜底

    def resolve_by_geometry(
        self,
        geometry: CanvasGeometry,
        *,
        local_x: float,
        local_y: float,
    ) -> ScrollOffset:
        """按黄点在窗口中的位置推算卷轴偏移（**兜底方案**）。

        原理（QQ 文档第 8 节）：黄点靠近窗口左/上侧时，假设相机在画布左/上端；
        靠近右/下侧时，假设相机在画布右/下端；中央死区做线性插值。

        **这不是精确解**，只在没有完整画布时使用。
        """
        if geometry.scrolls_horizontally:
            offset_x = self._axis_offset(
                local=float(local_x),
                visible=geometry.visible_w,
                max_offset=geometry.max_offset_x,
            )
        else:
            offset_x = 0.0

        if geometry.scrolls_vertically:
            offset_y = self._axis_offset(
                local=float(local_y),
                visible=geometry.visible_h,
                max_offset=geometry.max_offset_y,
            )
        else:
            offset_y = 0.0

        return ScrollOffset(
            offset_x=offset_x,
            offset_y=offset_y,
            method="geometry",
            # 几何兜底本质是猜测，置信度给低值。
            confidence=0.3,
        )

    def _axis_offset(self, *, local: float, visible: int, max_offset: float) -> float:
        """单轴偏移推算。"""
        if max_offset <= 0.0:
            return 0.0
        ratio = self._dead_zone_ratio
        low_edge = visible * (0.5 - ratio)
        high_edge = visible * (0.5 + ratio)
        if local >= high_edge:
            return max_offset
        if local <= low_edge:
            return 0.0
        span = high_edge - low_edge
        if span <= 0.0:
            return 0.0
        progress = (local - low_edge) / span
        return max_offset * progress

    # ------------------------------------------------------------------ 模板匹配

    def resolve_by_template(
        self,
        canvas_gray: np.ndarray,
        visible_gray: np.ndarray,
    ) -> ScrollOffset:
        """用模板匹配求偏移（**主方案，需要完整画布**）。

        `canvas_gray` 是完整画布灰度图，`visible_gray` 是当前窗口灰度图。
        返回 `max_loc` 作为偏移。

        **当前没有可用的画布数据**（实测目标地图都无 `canvas` 字段），
        本方法保留接口，等画布到位后再启用并补回归测试。
        """
        raise NotImplementedError(
            "模板匹配需要完整画布 PNG；实测目标地图（120000200/101020000）"
            "均无 canvas 字段。请先用 resolve_by_geometry，或从 WZ 提取画布。"
        )

    # ------------------------------------------------------------------ 统一入口

    def resolve(
        self,
        geometry: CanvasGeometry,
        *,
        local_x: float,
        local_y: float,
        canvas_gray: np.ndarray | None = None,
        visible_gray: np.ndarray | None = None,
    ) -> ScrollOffset:
        """求偏移：有画布走模板匹配，没有走几何兜底。"""
        if not geometry.scrolls_horizontally and not geometry.scrolls_vertically:
            return ScrollOffset(offset_x=0.0, offset_y=0.0, method="none", confidence=1.0)
        if canvas_gray is not None and visible_gray is not None:
            return self.resolve_by_template(canvas_gray, visible_gray)
        return self.resolve_by_geometry(geometry, local_x=local_x, local_y=local_y)
