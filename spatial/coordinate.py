"""坐标系模型：任何坐标必须携带 system 标识（硬约束 3）。

设计要点
--------
1. **禁止无标识坐标**：Coordinate 的两个字段都是必填的，没有默认值。
   想构造坐标就必须明确回答"这是地图坐标还是视口坐标"。
2. **禁止跨系统静默换算**：map 与 viewport 之间的转换必须显式经过
   MapViewport（见 map_view.py），Coordinate 自身绝不偷偷加 offset。
3. **禁止跨系统比较**：`__eq__` 只在 system 相同且 value 相同时成立；
   map 坐标 (10, 20) 与 viewport 坐标 (10, 20) 是**不同**的坐标。
   想比较位置是否相同，必须先换算到同一系统。

坐标系语义
----------
- **map**：地图坐标系。整张地图的绝对坐标，与当前画面无关。
  A 项目录制的路线 JSON 里的 position 全部是 map 坐标。
- **viewport**：视口坐标系。当前截图/窗口内的像素坐标，
  原点在窗口左上角。perception 输出的 bbox 属于这一系。

非滚轴地图（MVP 唯一目标）的 viewport_offset 恒为 (0, 0)，
但接口保留 offset 字段，为将来的滚轴地图留位（硬约束 3 的前瞻部分）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

#: 地图坐标系标识。
SYSTEM_MAP: Final[str] = "map"

#: 视口坐标系标识。
SYSTEM_VIEWPORT: Final[str] = "viewport"

#: 允许的坐标系标识集合。
VALID_SYSTEMS: Final[frozenset[str]] = frozenset({SYSTEM_MAP, SYSTEM_VIEWPORT})

#: 地图坐标点的容器类型（x, y 整数）。
Point = tuple[int, int]


class CoordinateError(ValueError):
    """坐标模型违规（缺 system、system 非法、类型非法等）。"""


def _is_int(value: object) -> bool:
    """严格整数判定：bool 是 int 的子类，必须排除。"""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class Coordinate:
    """带坐标系标识的二维整数坐标。

    构造即校验：system 必须是 map / viewport 之一，x / y 必须是真整数。
    不存在"无标识坐标"，也不存在"先构造后补标识"的路径。
    """

    x: int
    y: int
    system: str

    def __post_init__(self) -> None:
        if not isinstance(self.system, str) or self.system not in VALID_SYSTEMS:
            raise CoordinateError(
                f"坐标必须携带合法坐标系标识（{sorted(VALID_SYSTEMS)}），实际：{self.system!r}"
            )
        for name, value in (("x", self.x), ("y", self.y)):
            if not _is_int(value):
                raise CoordinateError(f"坐标 {name} 必须是整数，实际：{value!r}")

    @classmethod
    def map_point(cls, x: int, y: int) -> Coordinate:
        """构造地图坐标。"""
        return cls(x=x, y=y, system=SYSTEM_MAP)

    @classmethod
    def viewport_point(cls, x: int, y: int) -> Coordinate:
        """构造视口坐标。"""
        return cls(x=x, y=y, system=SYSTEM_VIEWPORT)

    @property
    def is_map(self) -> bool:
        """是否为地图坐标。"""
        return self.system == SYSTEM_MAP

    @property
    def is_viewport(self) -> bool:
        """是否为视口坐标。"""
        return self.system == SYSTEM_VIEWPORT

    def as_tuple(self) -> Point:
        """返回 (x, y)。不携带坐标系，仅供同系统内部使用。"""
        return (self.x, self.y)

    def require_same_system(self, other: Coordinate) -> None:
        """要求两个坐标属于同一坐标系，否则抛 CoordinateError。

        跨系统运算必须先显式换算，本方法用于把"忘记换算"变成显式错误。
        """
        if not isinstance(other, Coordinate):
            raise CoordinateError(f"只能与 Coordinate 比较，实际：{type(other).__name__}")
        if self.system != other.system:
            raise CoordinateError(
                f"跨坐标系运算被禁止：{self.system} 与 {other.system}，"
                "必须先经 MapViewport 换算到同一系统"
            )

    def distance_to(self, other: Coordinate) -> float:
        """同一坐标系内的欧氏距离。跨系统直接抛错，不做隐式换算。"""
        self.require_same_system(other)
        return float(((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5)

    def __str__(self) -> str:
        return f"({self.x}, {self.y})@{self.system}"
