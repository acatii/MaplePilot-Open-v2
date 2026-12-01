"""地图视口：map 坐标与 viewport 坐标之间的唯一换算入口。

非滚轴地图（MVP 唯一目标）的 offset 恒为 (0, 0)：画面不滚动，
视口左上角永远对应地图原点。

**offset 与 scale 是两件不同的事，不得混为一谈**：
- offset：画面滚动导致的平移，非滚轴地图恒为 0（MVP 边界）；
- scale：1 个地图单位等于几个视口像素。
  A 的路线 JSON 用的是地图单位（实测 x∈[43,118]、y∈[7,60]），
  而模板匹配给出的是视口像素。这两个数是不同量纲，必须显式换算，
  绝不能因为"看起来都是整数"就当成同一种坐标（硬约束 3 的实质）。

scale 默认 1（IDENTITY_SCALE），表示"不缩放"。这是**未知时的正确默认**：
不猜真实比例，由调用方显式传入实测值。滚轴地图在本阶段明确排除，
但接口保留 offset，使将来的滚轴支持只需填充 offset，不必改动调用方。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from .coordinate import (
    SYSTEM_MAP,
    SYSTEM_VIEWPORT,
    Coordinate,
    CoordinateError,
    _is_int,
)

#: 非滚轴地图的固定 offset。
ZERO_OFFSET: Final[tuple[int, int]] = (0, 0)

#: 不缩放时的比例（1 个地图单位 = 1 个视口像素）。
IDENTITY_SCALE: Final[int] = 1


@dataclass(frozen=True, slots=True)
class MapViewport:
    """视口相对地图的偏移与比例。

    offset_x / offset_y 表示"视口左上角在地图坐标系中的位置"；
    scale_x / scale_y 表示"1 个地图单位等于几个视口像素"：

        viewport_x = (map_x - offset_x) * scale_x
        map_x      = offset_x + viewport_x // scale_x

    offset 与 scale 都必须是正整数量级的整数：offset 可为负，
    scale 必须 ≥ 1（比例为 0 或负数会让换算不可逆）。
    """

    offset_x: int = 0
    offset_y: int = 0
    scale_x: int = IDENTITY_SCALE
    scale_y: int = IDENTITY_SCALE

    def __post_init__(self) -> None:
        for name, value in (("offset_x", self.offset_x), ("offset_y", self.offset_y)):
            if not _is_int(value):
                raise CoordinateError(f"{name} 必须是整数，实际：{value!r}")
        for name, value in (("scale_x", self.scale_x), ("scale_y", self.scale_y)):
            if not _is_int(value):
                raise CoordinateError(f"{name} 必须是整数，实际：{value!r}")
            if value < 1:
                raise CoordinateError(f"{name} 必须 ≥ 1（比例不能为 0 或负），实际：{value}")

    @property
    def offset(self) -> tuple[int, int]:
        """(offset_x, offset_y)。"""
        return (self.offset_x, self.offset_y)

    @property
    def scale(self) -> tuple[int, int]:
        """(scale_x, scale_y)。"""
        return (self.scale_x, self.scale_y)

    @property
    def is_static(self) -> bool:
        """是否为非滚轴（offset 为零）。MVP 要求恒为 True。"""
        return self.offset == ZERO_OFFSET

    @property
    def is_identity_scale(self) -> bool:
        """是否为 1:1 比例（未做任何缩放）。"""
        return self.scale == (IDENTITY_SCALE, IDENTITY_SCALE)

    @classmethod
    def static(cls, *, scale_x: int = IDENTITY_SCALE, scale_y: int = IDENTITY_SCALE) -> MapViewport:
        """构造非滚轴地图的视口（offset = 0，比例可显式指定）。"""
        return cls(offset_x=0, offset_y=0, scale_x=scale_x, scale_y=scale_y)

    def require_static(self) -> None:
        """MVP 只允许非滚轴地图；offset 非零时抛错而不是静默继续。"""
        if not self.is_static:
            raise CoordinateError(
                f"MVP 阶段只支持非滚轴地图（offset 必须为 (0, 0)），实际：{self.offset}"
            )

    def viewport_to_map(self, coordinate: Coordinate) -> Coordinate:
        """视口坐标 -> 地图坐标（先减 offset，再按比例缩小）。"""
        if not isinstance(coordinate, Coordinate):
            raise CoordinateError(f"只能换算 Coordinate，实际：{type(coordinate).__name__}")
        if coordinate.system != SYSTEM_VIEWPORT:
            raise CoordinateError(
                f"viewport_to_map 需要 viewport 坐标，实际：{coordinate.system}"
            )
        return Coordinate(
            x=self.offset_x + coordinate.x // self.scale_x,
            y=self.offset_y + coordinate.y // self.scale_y,
            system=SYSTEM_MAP,
        )

    def map_to_viewport(self, coordinate: Coordinate) -> Coordinate:
        """地图坐标 -> 视口坐标（先按比例放大，再加 offset）。"""
        if not isinstance(coordinate, Coordinate):
            raise CoordinateError(f"只能换算 Coordinate，实际：{type(coordinate).__name__}")
        if coordinate.system != SYSTEM_MAP:
            raise CoordinateError(
                f"map_to_viewport 需要 map 坐标，实际：{coordinate.system}"
            )
        return Coordinate(
            x=(coordinate.x - self.offset_x) * self.scale_x,
            y=(coordinate.y - self.offset_y) * self.scale_y,
            system=SYSTEM_VIEWPORT,
        )

    def contains_viewport_point(self, coordinate: Coordinate, width: int, height: int) -> bool:
        """判断视口坐标是否落在 width x height 的画面内。"""
        if coordinate.system != SYSTEM_VIEWPORT:
            raise CoordinateError(
                f"contains_viewport_point 需要 viewport 坐标，实际：{coordinate.system}"
            )
        return 0 <= coordinate.x < width and 0 <= coordinate.y < height

    def __str__(self) -> str:
        return f"MapViewport(offset={self.offset}, scale={self.scale})"
