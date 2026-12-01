"""第三层：小地图像素 -> 世界坐标（坐标转换，全局决策的基础）。

为什么单独成层（用户明确要求保留坐标转换）：

- 坐标换算是**全局决策的基础**——决策层拿到的必须是 world 坐标，不能退回纯像素；
- 但它与「像素识别」是**两种完全不同的失败模式**：像素识别会因画面变化而抖动，
  换算只会因为标定缺失而失败。拆开后，前者失败不影响后者的可测试性，
  后者未标定时也只拒绝换算，不会连累感知层。

分层归属（架构硬约束）：

    perception 只输出像素（第一层 BBox + 第二层质心），**不得** import spatial；
    本模块属于 spatial，负责把像素换算成 Coordinate(system="map")。

    perception.self_locator.MarkerFix --[本模块]--> spatial.coordinate.Coordinate

参考实现思路：Auto Maple / Micheal-tcy 的定位链路同样把「锁定小地图」与
「像素 -> 坐标」拆成独立阶段，避免单点失败导致整条链路崩溃。
"""

from __future__ import annotations

from spatial.coordinate import Coordinate
from spatial.minimap_map import (
    MinimapMapError,
    MinimapToWorldMapper,
    UncalibratedMinimapMapper,
)

#: 第三层接受的输入类型名（避免 spatial 反向 import perception，破坏分层）。
#: 只要对象具备 px / py 两个浮点属性，就是第二层的输出。
MARKER_PIXEL_FIELDS: tuple[str, str] = ("px", "py")


class CoordinateStageError(MinimapMapError):
    """第三层的编排/入参错误。"""


def _require_marker_pixel(marker: object) -> tuple[float, float]:
    """校验入参具备 px / py，并取出像素坐标（duck typing，避免反向依赖）。

    用鸭子类型而不是 import perception：spatial 不能反向依赖 perception，
    否则会形成循环依赖，也会破坏"perception 只做感知"的边界。
    """
    if marker is None:
        raise CoordinateStageError("第三层需要第二层的标记输出，实际收到 None")
    values: list[float] = []
    for field in MARKER_PIXEL_FIELDS:
        if not hasattr(marker, field):
            raise CoordinateStageError(
                f"第三层需要带 px/py 的标记对象，实际 {type(marker).__name__} 缺少 {field!r}"
            )
        raw = getattr(marker, field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise CoordinateStageError(f"{field} 必须是数值，实际：{raw!r}")
        values.append(float(raw))
    return (values[0], values[1])


class CoordinateStage:
    """**第三层**：小地图内容区像素 -> 世界坐标（保留坐标转换，这是全局决策的基础）。

    这一层**不做任何像素处理**，只做纯数学换算，因此可以完全脱离 OpenCV 单测。
    它依赖 ``MinimapToWorldMapper`` 接口：

    - 未标定时传 ``UncalibratedMinimapMapper``，所有换算显式抛
      ``NotCalibratedError``（绝不猜坐标）；
    - 标定后传 ``AffineMinimapMapper``，换算为
      ``world = origin + pixel * scale``（``flip_y=False`` 时 y 同向）。

    坐标基准是第二层的内容区像素（相对小地图**内容区**，不是整个 UI 窗口）——
    比例尺只对地图内容区有意义，把标题栏高度算进去会整体偏移。
    """

    def __init__(self, mapper: MinimapToWorldMapper) -> None:
        if not isinstance(mapper, MinimapToWorldMapper):
            raise CoordinateStageError(
                f"CoordinateStage 需要 MinimapToWorldMapper，实际：{type(mapper).__name__}"
            )
        self._mapper = mapper

    @property
    def mapper(self) -> MinimapToWorldMapper:
        """当前使用的换算器。"""
        return self._mapper

    @property
    def calibrated(self) -> bool:
        """是否已标定（未标定时 to_world 一定抛错）。"""
        return bool(self._mapper.calibrated)

    def to_world(self, marker: object) -> Coordinate:
        """把第二层的标记质心换算成世界坐标。

        换算公式（``flip_y=False``，实测 y 同向）：

        ``world_x = origin_x + px * scale_x``

        ``world_y = origin_y + py * scale_y``

        未标定时抛 ``NotCalibratedError``。
        """
        pixel_x, pixel_y = _require_marker_pixel(marker)
        return self._mapper.to_world(pixel_x, pixel_y)

    def __str__(self) -> str:
        return f"CoordinateStage(calibrated={self.calibrated}, mapper={self._mapper})"


def default_coordinate_stage() -> CoordinateStage:
    """默认的第三层：未标定，一律拒绝换算（绝不猜坐标）。"""
    return CoordinateStage(UncalibratedMinimapMapper())


__all__ = [
    "MARKER_PIXEL_FIELDS",
    "CoordinateStage",
    "CoordinateStageError",
    "default_coordinate_stage",
]