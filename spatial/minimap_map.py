"""小地图相对像素 -> 地图（world）坐标的标定与换算接口（阶段 4 第三部分）。

背景
----
perception/self_locator.py 只负责在**小地图画面内**找到"我方标记"，
输出的是小地图内的相对像素坐标；它不 import spatial（项目规则禁止 3：
perception 内不做决策、不依赖 spatial）。把像素换算成地图坐标属于 spatial，
因为只有 spatial 拥有坐标系模型（Coordinate 必须带 system 标识，硬约束 3）。

为什么默认拒绝而不是猜
----------------------
小地图的原点、比例、y 轴方向取决于客户端的 UI 缩放与截图方式，
只能由用户实测提供。没有真实标定数据时，任何"看起来差不多"的换算都是猜测；
猜错会让角色走向错误的地图位置，比显式报错危险得多。
因此默认实现是 UncalibratedMinimapMapper：to_world / to_minimap 一律抛
NotCalibratedError，直到用户给出实测参数、换成 AffineMinimapMapper。

仿射换算模型
------------
scale 表示"1 个小地图像素等于多少 world 单位"：

    flip_y = False（小地图 y 与 world y 同向，均向下为正）
        world_x = origin_x + minimap_x * scale_x
        world_y = origin_y + minimap_y * scale_y

    flip_y = True（小地图 y 向下、world y 向上，y 轴取反）
        world_x = origin_x + minimap_x * scale_x
        world_y = origin_y - minimap_y * scale_y

反向换算严格取上式之逆。world 坐标必须是整数（Coordinate 约束），
故正向换算按四舍五入取整，往返误差上限为 0.5 / scale 个小地图像素。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Final

from .coordinate import Coordinate

#: 未标定时统一使用的说明（错误信息里必须点明"需要用户提供坐标系标定"）。
UNCALIBRATED_REASON: Final[str] = (
    "需要用户提供坐标系标定（origin_x/origin_y、scale_x/scale_y、flip_y 的实测值）；"
    "本阶段拒绝猜测"
)


class MinimapMapError(RuntimeError):
    """小地图 <-> 世界坐标换算失败（标定非法、坐标系统不符、数值非法）。"""


class NotCalibratedError(MinimapMapError):
    """尚未标定：拒绝换算，而不是猜一个"差不多"的坐标。"""


class CoordinateOutOfBounds(MinimapMapError):
    """换算结果越出地图世界坐标 bounds：拒绝输出越界坐标。"""


def _normalize_content_size(content_size: object) -> tuple[int, int] | None:
    """把内容区尺寸归一化为 (width, height)；None 表示未提供/未绑定。"""
    if content_size is None:
        return None
    if isinstance(content_size, (tuple, list)) and len(content_size) == 2:
        width, height = content_size
        if isinstance(width, bool) or isinstance(height, bool):
            raise MinimapMapError(f"content_size 不能是 bool：{content_size!r}")
        if not isinstance(width, int) or not isinstance(height, int):
            raise MinimapMapError(f"content_size 必须是两个整数：{content_size!r}")
        if width <= 0 or height <= 0:
            raise MinimapMapError(f"content_size 必须为正：{content_size!r}")
        return (int(width), int(height))
    raise MinimapMapError(f"content_size 必须是 (w, h) 或 None：{content_size!r}")


def _fmt_content_size(content_size: tuple[int, int] | None) -> str:
    """内容区尺寸的稳定文本形式（错误信息用）。"""
    if content_size is None:
        return "未绑定"
    return f"{content_size[0]}x{content_size[1]}"

def _is_real_number(value: object) -> bool:
    """严格实数判定：bool 是 int 的子类，绝不能当数值使用。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_finite(value: object, *, name: str) -> float:
    """校验有限实数并返回 float 形式（bool / NaN / inf / 非数值一律拒绝）。"""
    if not _is_real_number(value):
        raise MinimapMapError(f"{name} 必须是 int/float 实数（bool 不算数值），实际：{value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise MinimapMapError(f"{name} 超出浮点表示范围，实际：{value!r}") from exc
    if not math.isfinite(number):
        raise MinimapMapError(f"{name} 必须是有限数值（拒绝 NaN / inf），实际：{value!r}")
    return number


def _round_to_int(value: float, *, name: str) -> int:
    """world 坐标必须是整数：四舍五入（.5 向 +inf 取整），误差 ≤ 0.5。"""
    if not math.isfinite(value):
        raise MinimapMapError(f"换算结果 {name} 非有限（溢出或 NaN），拒绝取整：{value!r}")
    return int(math.floor(value + 0.5))


def _require_map_coordinate(point: object, *, where: str) -> Coordinate:
    """要求传入 map 坐标；viewport 坐标必须显式换算，绝不隐式处理。"""
    if not isinstance(point, Coordinate):
        raise MinimapMapError(f"{where} 只能换算 Coordinate，实际：{type(point).__name__}")
    if not point.is_map:
        raise MinimapMapError(
            f"{where} 只接受 map 坐标（硬约束 3：跨系统必须显式换算），"
            f"实际：{point.system}"
        )
    return point


@dataclass(frozen=True, slots=True)
class MinimapCalibration:
    """小地图 -> world 的仿射标定参数（全部由用户实测提供，代码不猜）。

    兼容两种用法：

    1. 旧式单条标定（不传 map_id/尺寸/evidence）：字段与行为保持原样，
       供 probe 的命令行参数与旧测试继续使用；
    2. 双维度标定记录：额外带 map_id + content_size + evidence（+ 可选 bounds），
       由 CalibrationTable 按 (map_id, content_W, content_H) 索引。
       记录模式强制要求 evidence（含 role_visible_position 字段），缺失即非法。
    """

    origin_x: float = 0.0
    origin_y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    flip_y: bool = False
    map_id: str = ""
    content_width: int = 0
    content_height: int = 0
    evidence: CalibrationEvidence | None = None
    bounds: MapBounds | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("origin_x", self.origin_x),
            ("origin_y", self.origin_y),
            ("scale_x", self.scale_x),
            ("scale_y", self.scale_y),
        ):
            _require_finite(value, name=name)
        for name, value in (("scale_x", self.scale_x), ("scale_y", self.scale_y)):
            if float(value) <= 0.0:  # type: ignore[arg-type]
                raise MinimapMapError(
                    f"{name} 必须 > 0（比例不能为 0 或负，否则换算不可逆），实际：{value!r}"
                )
        if not isinstance(self.flip_y, bool):
            raise MinimapMapError(
                f"flip_y 必须是 bool（不接受 0/1 之类的数值），实际：{self.flip_y!r}"
            )

        has_record_bits = (
            bool(self.map_id)
            or self.content_width != 0
            or self.content_height != 0
            or self.evidence is not None
            or self.bounds is not None
        )
        if not has_record_bits:
            return
        if not isinstance(self.map_id, str) or not self.map_id.strip():
            raise MinimapMapError("双维度标定记录必须提供非空 map_id")
        for name, value in (
            ("content_width", self.content_width),
            ("content_height", self.content_height),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise MinimapMapError(
                    f"{name} 必须是正整数（双维度记录），实际：{value!r}"
                )
        if not isinstance(self.evidence, CalibrationEvidence):
            raise MinimapMapError(
                "双维度标定记录缺少 evidence：必须包含 "
                "frames/residual_px/measured_at/source/role_visible_position"
            )
        if self.bounds is not None and not isinstance(self.bounds, MapBounds):
            raise MinimapMapError(
                f"bounds 必须是 MapBounds 或 None，实际：{type(self.bounds).__name__}"
            )

    @property
    def content_size(self) -> tuple[int, int] | None:
        """内容区尺寸 (w, h)；旧式单条标定返回 None。"""
        if self.content_width > 0 and self.content_height > 0:
            return (self.content_width, self.content_height)
        return None

    @property
    def key(self) -> tuple[str, int, int] | None:
        """双维度主键 (map_id, content_W, content_H)；非记录返回 None。"""
        size = self.content_size
        if size is None or not self.map_id:
            return None
        return (self.map_id, size[0], size[1])

    @property
    def is_record(self) -> bool:
        """是否是可用于 CalibrationTable 的双维度记录。"""
        return self.key is not None


class MinimapToWorldMapper(ABC):
    """小地图像素 <-> 地图坐标换算器的抽象接口。

    loop / decision 只依赖本接口：拿到 UncalibratedMinimapMapper 时必须准备好
    接 NotCalibratedError（表示"本轮无法做闭环视觉定位"）；
    用户给出实测参数后替换为 AffineMinimapMapper，调用方代码无需改动。
    """

    @property
    @abstractmethod
    def calibrated(self) -> bool:
        """是否已完成真实标定；False 表示换算一律拒绝。"""

    @abstractmethod
    def to_world(self, minimap_x: float, minimap_y: float) -> Coordinate:
        """小地图内相对像素 -> map 坐标（Coordinate.system == "map"）。"""

    @abstractmethod
    def to_minimap(self, point: Coordinate) -> tuple[float, float]:
        """map 坐标 -> 小地图内相对像素；只接受 map 坐标，跨系统抛 MinimapMapError。"""


class UncalibratedMinimapMapper(MinimapToWorldMapper):
    """默认实现：未标定 -> 显式拒绝换算，绝不猜测。

    用户提供 origin_x/origin_y、scale_x/scale_y、flip_y 的实测值后，
    改用 AffineMinimapMapper；在此之前所有换算调用都会抛 NotCalibratedError。
    """

    @property
    def calibrated(self) -> bool:
        """未标定。"""
        return False

    def to_world(self, minimap_x: float, minimap_y: float) -> Coordinate:
        """未标定：拒绝换算（不猜坐标）。"""
        raise NotCalibratedError(f"小地图像素 -> 世界坐标尚未标定：{UNCALIBRATED_REASON}")

    def to_minimap(self, point: Coordinate) -> tuple[float, float]:
        """未标定：拒绝反算（不猜像素）。"""
        raise NotCalibratedError(f"世界坐标 -> 小地图像素尚未标定：{UNCALIBRATED_REASON}")

    def __str__(self) -> str:
        return "UncalibratedMinimapMapper(未标定，拒绝换算)"


class AffineMinimapMapper(MinimapToWorldMapper):
    """基于仿射标定的换算器：像素 * scale + origin（flip_y 时 y 轴取反）。

    两种绑定方式：

    - AffineMinimapMapper(MinimapCalibration(...))：旧式单条标定；若该记录
      自带 content_size（双维度记录）则自动绑定；否则不做尺寸校验（旧行为）。
    - AffineMinimapMapper(table, map_id=..., content_size=(w, h))：从
      CalibrationTable 按 (map_id, w, h) 取记录；缺记录抛 NotCalibratedError。

    绑定尺寸后，to_world / to_minimap 可显式传 content_size 做二次校验；
    传入尺寸与绑定尺寸不一致 -> NotCalibratedError（绝不复用别的尺寸的标定）。
    换算结果越出地图 bounds -> CoordinateOutOfBounds。
    """

    def __init__(
        self,
        calibration: MinimapCalibration | CalibrationTable,
        *,
        map_id: str | None = None,
        content_size: tuple[int, int] | None = None,
    ) -> None:
        if isinstance(calibration, CalibrationTable):
            if not isinstance(map_id, str) or not map_id.strip():
                raise MinimapMapError("CalibrationTable 模式必须提供非空 map_id")
            bound = _normalize_content_size(content_size)
            if bound is None:
                raise MinimapMapError("CalibrationTable 模式必须提供 content_size=(w, h)")
            record = calibration.require(map_id, bound)
            self._table: CalibrationTable | None = calibration
            self._map_id: str = map_id
            self._content_size: tuple[int, int] | None = bound
            self._calibration: MinimapCalibration = record
            return

        if not isinstance(calibration, MinimapCalibration):
            raise MinimapMapError(
                "AffineMinimapMapper 需要 MinimapCalibration 或 CalibrationTable，"
                f"实际：{type(calibration).__name__}"
            )
        record = calibration
        requested = _normalize_content_size(content_size) if content_size is not None else None
        if record.content_size is not None:
            if requested is not None and requested != record.content_size:
                raise NotCalibratedError(
                    "内容区尺寸不匹配：记录为 "
                    f"{_fmt_content_size(record.content_size)}，请求 "
                    f"{_fmt_content_size(requested)}；已标定尺寸："
                    f"{_fmt_content_size(record.content_size)}"
                )
            self._content_size = record.content_size
        else:
            self._content_size = requested
        self._table = None
        self._map_id = record.map_id or (map_id or "")
        self._calibration = record

    @property
    def calibration(self) -> MinimapCalibration:
        """当前使用的标定记录。"""
        return self._calibration

    @property
    def content_size(self) -> tuple[int, int] | None:
        """绑定的内容区尺寸；未绑定返回 None。"""
        return self._content_size

    @property
    def calibrated(self) -> bool:
        """已标定。"""
        return True

    def _check_content_size(self, content_size: tuple[int, int] | None) -> None:
        """校验调用方声明的像素所属内容区尺寸与绑定尺寸一致。"""
        if content_size is None:
            return
        requested = _normalize_content_size(content_size)
        bound = self._content_size
        if bound is not None and requested != bound:
            raise NotCalibratedError(
                "内容区尺寸不匹配：绑定 "
                f"{_fmt_content_size(bound)}，传入 {_fmt_content_size(requested)}；"
                f"已标定尺寸：{self._calibrated_sizes_text()}"
            )

    def _calibrated_sizes_text(self) -> str:
        if self._table is not None and self._map_id:
            sizes = self._table.sizes(self._map_id)
            return ", ".join(_fmt_content_size(size) for size in sizes) if sizes else "（无）"
        return _fmt_content_size(self._calibration.content_size)

    def _bounds(self) -> MapBounds | None:
        record = self._calibration
        if record.bounds is not None:
            return record.bounds
        if not record.map_id:
            return None
        raw = KNOWN_MAP_BOUNDS.get(record.map_id)
        return MapBounds(*raw) if raw is not None else None

    def _ensure_in_bounds(self, point: Coordinate) -> None:
        """校验换算结果在地图 bounds 内（含 BOUNDS_TOLERANCE_WORLD 容差）。

        为什么需要容差：小地图四边有留白（实测 左 2.2 / 右 3.6 / 上 7.5 / 下 8.0 像素），
        地图最边缘的点因留白/浮点误差可能被算到 bounds 外一点点。
        5.0 world 单位 ≈ 0.31 像素（scale≈15.9），只吸收这类边缘误差，
        不会放过真正越界的坐标（如 y=545 仍会被拒绝）。
        """
        bounds = self._bounds()
        if bounds is None:
            return
        tolerance = BOUNDS_TOLERANCE_WORLD
        if not (
            bounds.min_x - tolerance <= point.x <= bounds.max_x + tolerance
            and bounds.min_y - tolerance <= point.y <= bounds.max_y + tolerance
        ):
            raise CoordinateOutOfBounds(
                f"换算结果 {point} 越出地图 bounds {bounds}（容差 ±{tolerance}）"
                f"（map_id={self._calibration.map_id!r}）"
            )

    def to_world(
        self,
        minimap_x: float,
        minimap_y: float,
        *,
        content_size: tuple[int, int] | None = None,
    ) -> Coordinate:
        """小地图像素 -> map 坐标（按标定仿射换算，world 取整并做 bounds 校验）。"""
        self._check_content_size(content_size)
        pixel_x = _require_finite(minimap_x, name="minimap_x")
        pixel_y = _require_finite(minimap_y, name="minimap_y")
        calibration = self._calibration
        world_x = calibration.origin_x + pixel_x * calibration.scale_x
        delta_y = pixel_y * calibration.scale_y
        if calibration.flip_y:
            delta_y = -delta_y
        world_y = calibration.origin_y + delta_y
        point = Coordinate.map_point(
            _round_to_int(world_x, name="world_x"),
            _round_to_int(world_y, name="world_y"),
        )
        self._ensure_in_bounds(point)
        return point

    def to_minimap(
        self,
        point: Coordinate,
        *,
        content_size: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """map 坐标 -> 小地图像素（严格取 to_world 之逆）。"""
        self._check_content_size(content_size)
        map_point = _require_map_coordinate(point, where="to_minimap")
        calibration = self._calibration
        pixel_x = (map_point.x - calibration.origin_x) / calibration.scale_x
        if calibration.flip_y:
            pixel_y = (calibration.origin_y - map_point.y) / calibration.scale_y
        else:
            pixel_y = (map_point.y - calibration.origin_y) / calibration.scale_y
        return (pixel_x, pixel_y)

    def __str__(self) -> str:
        calibration = self._calibration
        size = _fmt_content_size(self._content_size)
        return (
            f"AffineMinimapMapper(map_id={self._map_id!r}, content={size}, "
            f"origin=({calibration.origin_x}, {calibration.origin_y}), "
            f"scale=({calibration.scale_x}, {calibration.scale_y}), "
            f"flip_y={calibration.flip_y})"
        )


# ---------------------------------------------------------------- 标定推算
#
# 上面说"默认拒绝猜测"，指的是**不允许凭空编一个标定值当默认**。
# 但标定值本身是可以从已知量推算出来的：只要知道地图的世界坐标范围（从解包 JSON
# 里算得出）和小地图的物理像素边长（从截图里模板匹配量得出），比例与偏移就是确定的。
# 本节的函数把这个推算过程写死成公式，供用户一次性生成 MinimapCalibration；
# 注意：默认的 mapper 仍然是 UncalibratedMinimapMapper，估算值必须显式选用，
# 因为"小地图是否显示整张地图""有没有内边距"这两件事只能靠实测确认。

#: 小地图物理边长（像素）的默认假设值。真实值应由 perception 的小地图定位实测得出。
DEFAULT_MINIMAP_SIDE_PX: Final[float] = 200.0

#: 适配方式一：拉伸填满。地图 x/y 各自独立缩放到小地图边长（scale_x != scale_y）。
MINIMAP_FIT_STRETCH: Final[str] = "stretch"

#: 适配方式二：等比包含。保持地图长宽比，短边方向留黑边（scale_x == scale_y）。
MINIMAP_FIT_CONTAIN: Final[str] = "contain"

MINIMAP_FIT_MODES: Final[frozenset[str]] = frozenset({MINIMAP_FIT_STRETCH, MINIMAP_FIT_CONTAIN})

#: bounds 校验容差（world 单位）：吸收小地图四边留白（左2.2/右3.6/上7.5/下8.0 像素）
#: 造成的边缘点误差。5.0 world ≈ 0.31 像素（scale≈15.9）；不放过真正越界（如 y=545）。
BOUNDS_TOLERANCE_WORLD: Final[float] = 5.0

#: 已从 data/legacy/ 的解包 JSON 实测出的世界坐标范围（min_x, min_y, max_x, max_y）。
#: 数据变了必须重新用 scripts/calibrate_minimap.py 推算，不要手改这里的数字。
KNOWN_MAP_BOUNDS: Final[dict[str, tuple[int, int, int, int]]] = {
    "神秘岛 - 王冠之地": (-940, -866, 940, 240),
    "王冠之地-新": (43, 7, 118, 60),
}


@dataclass(frozen=True, slots=True)
class MapBounds:
    """地图的世界坐标包围盒（min_x, min_y, max_x, max_y），y 向上为正。"""

    min_x: int
    min_y: int
    max_x: int
    max_y: int

    def __post_init__(self) -> None:
        for name, value in (
            ("min_x", self.min_x),
            ("min_y", self.min_y),
            ("max_x", self.max_x),
            ("max_y", self.max_y),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise MinimapMapError(f"{name} 必须是整数：{value!r}")
        if self.max_x <= self.min_x:
            raise MinimapMapError(f"max_x 必须大于 min_x：{self.min_x}..{self.max_x}")
        if self.max_y <= self.min_y:
            raise MinimapMapError(f"max_y 必须大于 min_y：{self.min_y}..{self.max_y}")

    @property
    def span_x(self) -> int:
        """地图在 x 方向的跨度（world 单位）。"""
        return self.max_x - self.min_x

    @property
    def span_y(self) -> int:
        """地图在 y 方向的跨度（world 单位）。"""
        return self.max_y - self.min_y

    @property
    def aspect(self) -> float:
        """宽高比 span_x / span_y。"""
        return self.span_x / self.span_y

    def __str__(self) -> str:
        return (
            f"MapBounds(x[{self.min_x}, {self.max_x}] "
            f"y[{self.min_y}, {self.max_y}] {self.span_x}x{self.span_y})"
        )


@dataclass(frozen=True, slots=True)
class CalibrationEvidence:
    """一条双维度标定记录的实测证据（全部字段必填）。"""

    frames: int
    residual_px: float
    measured_at: str
    source: str
    role_visible_position: str

    def __post_init__(self) -> None:
        if isinstance(self.frames, bool) or not isinstance(self.frames, int) or self.frames < 1:
            raise MinimapMapError(f"frames 必须是 >=1 的整数，实际：{self.frames!r}")
        residual = _require_finite(self.residual_px, name="residual_px")
        if residual < 0.0:
            raise MinimapMapError(f"residual_px 不能为负，实际：{self.residual_px!r}")
        for name, value in (("measured_at", self.measured_at), ("source", self.source)):
            if not isinstance(value, str) or not value.strip():
                raise MinimapMapError(f"{name} 必须是非空字符串，实际：{value!r}")
        if not isinstance(self.role_visible_position, str):
            raise MinimapMapError(
                "role_visible_position 必须是字符串"
                "（标定采样时角色可见位置描述；可为空字符串，但字段必须存在）"
            )

    @classmethod
    def from_dict(cls, data: object) -> CalibrationEvidence:
        """从 dict 构造；缺 role_visible_position 等必填字段直接拒绝。"""
        if not isinstance(data, dict):
            raise MinimapMapError(f"evidence 必须是 dict，实际：{type(data).__name__}")
        required = ("frames", "residual_px", "measured_at", "source", "role_visible_position")
        missing = [name for name in required if name not in data]
        if missing:
            raise MinimapMapError(
                f"evidence 缺少必填字段：{missing}（role_visible_position 也是必填）"
            )
        return cls(**{name: data[name] for name in required})

    def __str__(self) -> str:
        return (
            f"CalibrationEvidence(frames={self.frames}, residual_px={self.residual_px:.3f}, "
            f"measured_at={self.measured_at!r}, source={self.source!r}, "
            f"role_visible_position={self.role_visible_position!r})"
        )


class CalibrationTable:
    """按 (map_id, content_W, content_H) 主键索引的双维度标定表。

    每条记录必须带 evidence（含 role_visible_position），否则 add 直接拒绝；
    同 (map_id, W, H) 不允许重复注册（避免静默覆盖实测数据）。
    """

    def __init__(self) -> None:
        self._records: dict[tuple[str, int, int], MinimapCalibration] = {}

    def add(self, record: MinimapCalibration) -> MinimapCalibration:
        """注册一条双维度记录；非法记录/重复主键立即抛 MinimapMapError。"""
        if not isinstance(record, MinimapCalibration):
            raise MinimapMapError(f"只能加入 MinimapCalibration，实际：{type(record).__name__}")
        key = record.key
        if key is None:
            raise MinimapMapError(
                "双维度标定记录必须带 map_id + content_size + evidence；"
                f"实际 map_id={record.map_id!r} size={record.content_size} "
                f"evidence={record.evidence!r}"
            )
        if key in self._records:
            raise MinimapMapError(f"重复的标定记录：{key}")
        self._records[key] = record
        return record

    def get(
        self, map_id: str, content_size: tuple[int, int] | None
    ) -> MinimapCalibration | None:
        """按主键取记录；不存在返回 None。"""
        size = _normalize_content_size(content_size)
        if not map_id or size is None:
            return None
        return self._records.get((map_id, size[0], size[1]))

    def require(self, map_id: str, content_size: tuple[int, int] | None) -> MinimapCalibration:
        """按主键取记录；不存在抛 NotCalibratedError（消息列出已标定尺寸）。"""
        record = self.get(map_id, content_size)
        if record is not None:
            return record
        size = _normalize_content_size(content_size)
        raise NotCalibratedError(
            f"双维度标定缺失：(map_id={map_id!r}, content_size={_fmt_content_size(size)}) 无记录；"
            f"已标定尺寸：{self._sizes_text(map_id)}"
        )

    def sizes(self, map_id: str) -> list[tuple[int, int]]:
        """某地图已标定的全部内容区尺寸。"""
        return sorted((w, h) for (mid, w, h) in self._records if mid == map_id)

    def _sizes_text(self, map_id: str) -> str:
        sizes = self.sizes(map_id)
        return ", ".join(_fmt_content_size(size) for size in sizes) if sizes else "（无）"

    def map_ids(self) -> list[str]:
        """已标定的全部地图标识。"""
        return sorted({mid for (mid, _w, _h) in self._records})

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records.values())

    def __str__(self) -> str:
        return f"CalibrationTable({len(self._records)} records, maps={self.map_ids()})"

def estimate_calibration(
    bounds: MapBounds,
    minimap_side_px: float = DEFAULT_MINIMAP_SIDE_PX,
    *,
    fit: str = MINIMAP_FIT_STRETCH,
    inset_px: float = 0.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> MinimapCalibration:
    """从地图范围 + 小地图像素边长推算仿射标定参数（数学估算，非实测）。

    坐标约定
    --------
    小地图像素：(0, 0) 在左上角，x 向右、y 向下。
    世界坐标：x 向右、y 也**向下**为正（解包 JSON 的 y 与画面同向）。
    两者 y 轴同向，故结果恒为 flip_y=False。

    这条约定是**实测**结论，不是推测：把解包 JSON 的平台多边形按两种 flip
    分别投影到真实小地图内容区上，flip_y=False 时轮廓贴合亮区（命中率 95.3%），
    flip_y=True 时轮廓整体上下颠倒、与地形交叉错位。

    公式（fit="stretch"，默认）
    --------------------------
    设可用边长 u = minimap_side_px - 2 * inset_px，地图跨度 sx = span_x、sy = span_y：

        scale_x = sx / u              # 1 个小地图像素 = 多少 world 单位
        scale_y = sy / u
        origin_x = min_x - inset_px * scale_x
        origin_y = min_y - inset_px * scale_y

        world_x = origin_x + px * scale_x
        world_y = origin_y + py * scale_y      # flip_y=False

    推导：小地图左上角 (0,0) 对应地图左上角 (min_x, min_y)；
    右下角 (u, u) 对应 (max_x, max_y)，代入即可解出 scale 与 origin。

    公式（fit="contain"）
    --------------------
    等比缩放，短边方向留黑边：

        scale = max(sx, sy) / u       # scale_x == scale_y
        used_w = sx / scale           # 地图在 200px 里实际占的宽
        used_h = sy / scale
        pad_x = inset_px + (u - used_w) / 2
        pad_y = inset_px + (u - used_h) / 2
        origin_x = min_x - pad_x * scale
        origin_y = min_y - pad_y * scale

    参数
    ----
    bounds: 地图世界坐标范围。
    minimap_side_px: 小地图物理边长（像素），应来自 perception 的实测。
    fit: "stretch" 或 "contain"，见上。
    inset_px: 小地图四周的内边距（像素）。真实客户端的小地图常有 1~3 像素描边，
        把它算进去才不会整体偏移；不确定时留 0，后续用 offset_x/offset_y 微调。
    offset_x / offset_y: 最后的平移微调（world 单位），用于补偿实测残差。
    """
    if not isinstance(bounds, MapBounds):
        raise MinimapMapError(f"bounds 必须是 MapBounds，实际：{type(bounds).__name__}")
    side = _require_finite(minimap_side_px, name="minimap_side_px")
    inset = _require_finite(inset_px, name="inset_px")
    if side <= 0.0:
        raise MinimapMapError(f"minimap_side_px 必须 > 0，实际：{minimap_side_px!r}")
    if inset < 0.0:
        raise MinimapMapError(f"inset_px 不能为负，实际：{inset_px!r}")
    usable = side - 2.0 * inset
    if usable <= 0.0:
        raise MinimapMapError(
            f"inset_px 太大：可用边长 {usable} <= 0（side={side}, inset={inset}）"
        )
    if fit not in MINIMAP_FIT_MODES:
        raise MinimapMapError(f"fit 必须是 {sorted(MINIMAP_FIT_MODES)}，实际：{fit!r}")
    shift_x = _require_finite(offset_x, name="offset_x")
    shift_y = _require_finite(offset_y, name="offset_y")

    span_x = float(bounds.span_x)
    span_y = float(bounds.span_y)

    if fit == MINIMAP_FIT_STRETCH:
        scale_x = span_x / usable
        scale_y = span_y / usable
        origin_x = bounds.min_x - inset * scale_x
        origin_y = bounds.min_y - inset * scale_y
    else:
        scale = max(span_x, span_y) / usable
        scale_x = scale_y = scale
        pad_x = inset + (usable - span_x / scale) / 2.0
        pad_y = inset + (usable - span_y / scale) / 2.0
        origin_x = bounds.min_x - pad_x * scale
        origin_y = bounds.min_y - pad_y * scale

    return MinimapCalibration(
        origin_x=origin_x + shift_x,
        origin_y=origin_y + shift_y,
        scale_x=scale_x,
        scale_y=scale_y,
        flip_y=False,
    )


def default_calibration() -> MinimapCalibration:
    """默认估算标定：神秘岛 - 王冠之地 + 200px 小地图 + 拉伸填满。

    这是**数学估算**，不是实测。真实游戏里必须先跑 scripts/calibrate_minimap.py，
    用实际截图标定；未验证前不要拿它跑真实闭环。
    """
    return estimate_calibration(
        MapBounds(*KNOWN_MAP_BOUNDS["神秘岛 - 王冠之地"]),
        DEFAULT_MINIMAP_SIDE_PX,
    )



#: 实测标定（2026-11-08）：神秘岛 - 王冠之地，内容区 124x85。
#: 来源：R0/R1/R3 三绳顶 + 传送门(-863,-29) 联合最小二乘反解；
#: delta=+15.1 world 为"角色挂点比绳索端点低"的修正量（绳顶世界 y 加 delta 后再拟合），
#: 因此本记录输出的是**角色中心**世界坐标，而不是绳索端点坐标。
MEASURED_CROWN_ORIGIN: Final[tuple[float, float]] = (-969.7609864748747, -971.5505758540166)
MEASURED_CROWN_SCALE: Final[tuple[float, float]] = (15.848176752230273, 15.882510983576006)
#: 联合拟合的最大残差（像素）：4.2844 world / 15.848 ≈ 0.2703 px。
MEASURED_CROWN_RESIDUAL_PX: Final[float] = 0.2703


def measured_calibration_table() -> CalibrationTable:
    """返回已实测的双维度标定表（当前仅王冠之地 124x85 一条记录）。

    记录要点：
    - map_id + content_size(124x85) 三键之一，供 AffineMinimapMapper 表模式使用；
    - evidence 记录 frames=4（三条绳顶 + P2 平台面）、残差 0.2703px、测量日期、来源（含
       rope/platform 两种 delta 语义与传送门偏移说明）；
    - bounds 为地图世界坐标范围，用于换算越界校验（含 ±5 world 容差）。
    """
    table = CalibrationTable()
    table.add(
        MinimapCalibration(
            origin_x=MEASURED_CROWN_ORIGIN[0],
            origin_y=MEASURED_CROWN_ORIGIN[1],
            scale_x=MEASURED_CROWN_SCALE[0],
            scale_y=MEASURED_CROWN_SCALE[1],
            flip_y=False,
            map_id="神秘岛 - 王冠之地",
            content_width=124,
            content_height=85,
            evidence=CalibrationEvidence(
                frames=4,
                residual_px=MEASURED_CROWN_RESIDUAL_PX,
                measured_at="2026-11-08",
                source=(
                    "R0/R1/R3 三绳顶端 + 平台面(P2 左边缘 x=5,y=-519) 语义核验；"
                    "绳顶角色挂点修正 delta_rope=+15.1 world（角色爬绳停点比绳端低）；"
                    "平台站立 delta_platform=0（角色脚底=平台面）；"
                    "传送门(-863,-29) 曾以遮挡像素(6.793,59.345)参与历史联合拟合，"
                    "该像素经干净重测(7.5,59.5)证实存在约 0.76px 独立偏移，"
                    "故不作为无偏验证锚点"
                ),
                role_visible_position=(
                    "R0_top/R1_top/R3_top 三条绳顶端（角色挂点）"
                    " + P2 平台左边缘（角色脚底）"
                ),
            ),
            bounds=MapBounds(-940, -866, 940, 240),
        )
    )
    return table


#: 标定参考点：(小地图像素 x, 小地图像素 y, 世界坐标 x, 世界坐标 y)。
CalibrationPoint = tuple[float, float, float, float]


def _least_squares_affine(
    pairs: list[tuple[float, float]], *, name: str
) -> tuple[float, float, float]:
    """对 pixel -> world 的一组点做最小二乘直线拟合，返回 (origin, scale, max_residual)。

    模型：world = origin + pixel * scale（x 与 y 分开拟合，各自独立）。
    """
    if len(pairs) < 2:
        raise MinimapMapError(f"{name} 至少需要 2 个参考点，实际：{len(pairs)}")
    pixels = [p[0] for p in pairs]
    worlds = [p[1] for p in pairs]
    if len(set(pixels)) < 2:
        raise MinimapMapError(
            f"{name} 的参考点像素坐标全部相同，无法解出比例（至少需要 2 个不同的像素值）"
        )
    n = float(len(pairs))
    mean_px = sum(pixels) / n
    mean_wd = sum(worlds) / n
    var = sum((px - mean_px) ** 2 for px in pixels)
    if var <= 0.0:
        raise MinimapMapError(f"{name} 的像素方差为 0，无法解出比例")
    cov = sum((px - mean_px) * (wd - mean_wd) for px, wd in zip(pixels, worlds, strict=True))
    scale = cov / var
    if not math.isfinite(scale) or abs(scale) < 1e-12:
        raise MinimapMapError(f"{name} 解出的比例非法（{scale!r}），参考点可能共线或标错")
    origin = mean_wd - mean_px * scale
    residual = max(
        abs(origin + px * scale - wd) for px, wd in zip(pixels, worlds, strict=True)
    )
    return origin, scale, residual


def solve_calibration(points: list[CalibrationPoint]) -> tuple[MinimapCalibration, float]:
    """用实测参考点**反解**仿射标定（这是唯一严谨的微调方式）。

    模型（flip_y 恒为 False：小地图 y 与世界 y 同向，均向下为正）
    -----------------------------------------------------------
        world_x = origin_x + px * scale_x
        world_y = origin_y + py * scale_y

    每给一个参考点 (px, py, wx, wy)，就得到两条独立方程：
        wx = origin_x + px * scale_x
        wy = origin_y + py * scale_y
    因此 x 与 y 各需至少 2 个**像素值不同**的参考点；给更多点则做最小二乘，
    并返回最大残差用于判断标定质量。

    参数
    ----
    points: [(minimap_px, minimap_py, world_x, world_y), ...]，至少 2 个。
        世界坐标可以取整（解包 JSON 里就是整数），像素坐标可以是小数。

    返回
    ----
    (MinimapCalibration, 最大残差)。残差单位为 world 单位；
    若残差明显大于 1，说明参考点标错或小地图不是纯仿射（有非线性畸变）。
    """
    if not isinstance(points, (list, tuple)):
        raise MinimapMapError(f"points 必须是列表，实际：{type(points).__name__}")
    if len(points) < 2:
        raise MinimapMapError(f"至少需要 2 个参考点，实际：{len(points)}")

    x_pairs: list[tuple[float, float]] = []
    y_pairs: list[tuple[float, float]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 4:
            raise MinimapMapError(
                f"第 {index} 个参考点必须是 (px, py, world_x, world_y)，实际：{point!r}"
            )
        px = _require_finite(point[0], name=f"points[{index}].px")
        py = _require_finite(point[1], name=f"points[{index}].py")
        wx = _require_finite(point[2], name=f"points[{index}].world_x")
        wy = _require_finite(point[3], name=f"points[{index}].world_y")
        x_pairs.append((px, wx))
        y_pairs.append((py, wy))  # flip_y=False：像素 y 与世界 y 同向，直接正比例

    origin_x, scale_x, residual_x = _least_squares_affine(x_pairs, name="x 方向")
    origin_y, scale_y, residual_y = _least_squares_affine(y_pairs, name="y 方向")
    if scale_x <= 0.0 or scale_y <= 0.0:
        raise MinimapMapError(
            f"解出的比例必须 > 0（x={scale_x:.6f}, y={scale_y:.6f}）；"
            "若为负说明参考点的像素/世界坐标配反了"
        )
    calibration = MinimapCalibration(
        origin_x=origin_x,
        origin_y=origin_y,
        scale_x=scale_x,
        scale_y=scale_y,
        flip_y=False,
    )
    return calibration, max(residual_x, residual_y)