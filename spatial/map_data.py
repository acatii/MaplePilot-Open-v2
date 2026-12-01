"""离线解包地图数据加载器（`MapDataLoader`）。

数据来源
========
`${MAPLEPILOT_REFERENCE_ROOT}\\QQ\\maps_json\\<mapId>.json`（739 张，只读）。

**不是照搬 AI3 代码**，而是吸收它的数据模型设计：

- 它把 `footholds` 的 `next`/`prev` 指针保留下来，用于串联连续地形；
- 它把刷怪点的 `footholdId` 与 `walkAreaX1/X2` 一起保留，
  这样"怪物属于哪个平台、巡逻范围多大"无需视觉推断。

我们的实现差异
==============
1. AI3 用 dict 直接传递；我们用 `frozen dataclass`，不可变、可测试；
2. AI3 坐标无 system 标识；我们所有对外坐标必须经 `to_coordinate()`
   产出带 `system="map"` 的 `Coordinate`（硬约束 3）；
3. 未知字段不丢弃、不猜测，记入 `unknown_fields` 并 WARNING（与 `route.py` 一致）。

数据格式（实测 100000000.json）
==============================
- `footholds` 是**对象**（字典），键是 id 字符串；
- `ladderRopes` / `mobs` / `portals` 是**数组**；
- `miniMap` 是对象，含 centerX/centerY/width/height/magnification；
- **多数地图没有 `canvas` 字段**，此时画布尺寸只能用 `width / 2**mag` 推算。
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .coordinate import SYSTEM_MAP, Coordinate

LOGGER = logging.getLogger(__name__)

#: 默认地图数据目录（只读），可用环境变量覆盖。
_HOME = Path(os.environ.get("MAPLEPILOT_HOME", Path.home() / ".maplepilot")).expanduser()
DEFAULT_MAPS_DIR: Final[Path] = Path(
    os.environ.get("MAPLEPILOT_MAPS_DIR", _HOME / "maps_json")
).expanduser()

#: 小地图 `magnification` 缺失时的兜底值（实测多数地图为 4）。
DEFAULT_MAGNIFICATION: Final[int] = 4


class MapDataError(RuntimeError):
    """地图数据加载或解析失败。"""


def _require_int(payload: dict[str, Any], key: str, *, where: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise MapDataError(f"{where}.{key} 必须是整数，实际：{value!r}")
    return value


def _optional_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_float(payload: dict[str, Any], key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _known_keys(payload: dict[str, Any], allowed: set[str]) -> tuple[str, ...]:
    """返回 payload 里不属于 allowed 的键（未知字段，只记录不猜测）。"""
    return tuple(sorted(k for k in payload if k not in allowed))


@dataclass(frozen=True, slots=True)
class MapFoothold:
    """一段可站立的折线地形（来自 WZ `foothold`）。

    保留 `next`/`prev` 是为了串联连续地形（同一条链属于同一平台）。
    保留 `x1/y1/x2/y2` 是为了支持**斜坡**——绝不能把斜坡平均成水平线。
    """

    id: int
    x1: int
    y1: int
    x2: int
    y2: int
    next: int | None = None
    prev: int | None = None
    layer_id: int = 0
    group_id: int = 0
    piece: int = 0

    @property
    def is_vertical(self) -> bool:
        """是否为不可站立的侧墙（水平跨度 < 2 px）。"""
        return abs(self.x2 - self.x1) < 2

    @property
    def length(self) -> float:
        """线段长度（world px）。"""
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    def surface_y_at(self, x: float) -> float | None:
        """在指定 X 处的表面高度；X 不落在线段跨度内时返回 None。

        斜坡、微小台阶通过**局部线段插值**精确重构，绝不平均成水平线。
        """
        lo, hi = (self.x1, self.x2) if self.x1 <= self.x2 else (self.x2, self.x1)
        if not (lo <= x <= hi):
            return None
        dx = self.x2 - self.x1
        if abs(dx) < 1e-9:
            # 垂直线段：取较高端（y 越小越高）。
            return float(min(self.y1, self.y2))
        ratio = (float(x) - self.x1) / dx
        return float(self.y1) + ratio * (self.y2 - self.y1)


@dataclass(frozen=True, slots=True)
class MapLadderRope:
    """一段梯子或绳索（来自 WZ `ladderRope`）。"""

    id: int
    x: int
    y1: int
    y2: int
    is_ladder: bool = False

    @property
    def top_y(self) -> int:
        """顶端 Y（数值较小）。"""
        return min(self.y1, self.y2)

    @property
    def bottom_y(self) -> int:
        """底端 Y（数值较大）。"""
        return max(self.y1, self.y2)


@dataclass(frozen=True, slots=True)
class MapMobSpawn:
    """一个刷怪点（来自 WZ `life` 里 `type=m` 的条目）。

    `foothold_id` 与 `walk_x1/walk_x2` 是**数据自带的**关键信息：
    无需视觉推断就能知道"这只怪属于哪个平台、会在什么范围内巡逻"。
    """

    id: int
    x: int
    y: int
    foothold_id: int | None = None
    walk_x1: int | None = None
    walk_x2: int | None = None
    hidden: bool = False
    flip: bool = False
    mob_time: int = 0

    @property
    def patrol_width(self) -> int:
        """巡逻区间宽度；无 `walkArea` 数据时为 0。"""
        if self.walk_x1 is None or self.walk_x2 is None:
            return 0
        return abs(self.walk_x2 - self.walk_x1)


@dataclass(frozen=True, slots=True)
class MapPortal:
    """一个传送门。"""

    name: str
    x: int
    y: int
    type: int = 0
    to_map: int = 999999999
    to_name: str = ""

    @property
    def is_cross_map(self) -> bool:
        """是否跨地图传送（`to_map` 不是哨兵值 999999999）。"""
        return self.to_map != 999999999


@dataclass(frozen=True, slots=True)
class MapMiniMapMeta:
    """小地图元数据（世界坐标换算的依据）。"""

    width: int
    height: int
    center_x: int = 0
    center_y: int = 0
    magnification: int = DEFAULT_MAGNIFICATION
    has_canvas: bool = False

    @property
    def scale(self) -> float:
        """世界 px / 小地图像素 = `2 ** magnification`。

        **这是 `miniMap.width / canvas_w` 的数学推论**，不是独立公式：
        `canvas_w = width / 2**mag`，故 `width / canvas_w = 2**mag`。
        """
        return float(2 ** int(self.magnification))

    @property
    def canvas_width(self) -> int:
        """完整画布宽度（像素）。无 canvas 时按 `2**mag` 推算。"""
        return max(1, int(round(self.width / self.scale)))

    @property
    def canvas_height(self) -> int:
        """完整画布高度（像素）。无 canvas 时按 `2**mag` 推算。"""
        return max(1, int(round(self.height / self.scale)))


@dataclass(frozen=True, slots=True)
class MapData:
    """一张地图的完整离线数据。"""

    map_id: int
    footholds: tuple[MapFoothold, ...] = ()
    ladder_ropes: tuple[MapLadderRope, ...] = ()
    mobs: tuple[MapMobSpawn, ...] = ()
    portals: tuple[MapPortal, ...] = ()
    minimap: MapMiniMapMeta | None = None
    #: 视野边界 `(left, top, right, bottom)`，来自 `mapInfo`。
    vr_bounds: tuple[int, int, int, int] | None = None
    #: 未知字段（不丢弃、不猜测，仅记录）。
    unknown_fields: tuple[str, ...] = ()
    #: 数据来源路径（审计用）。
    source_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    # ---------- 便捷查询 ----------

    @property
    def foothold_by_id(self) -> dict[int, MapFoothold]:
        """id -> foothold 映射。"""
        return {f.id: f for f in self.footholds}

    @property
    def standable_footholds(self) -> tuple[MapFoothold, ...]:
        """可站立的 foothold（剔除垂直侧墙）。"""
        return tuple(f for f in self.footholds if not f.is_vertical)

    def footholds_at_x(self, x: float) -> tuple[MapFoothold, ...]:
        """返回所有在 X 处有表面的 foothold。"""
        return tuple(f for f in self.standable_footholds if f.surface_y_at(x) is not None)

    def surface_y_at(self, x: float) -> float | None:
        """X 处的最高表面高度（Y 越小越高）；没有平台时返回 None。"""
        candidates = [y for f in self.standable_footholds if (y := f.surface_y_at(x)) is not None]
        return min(candidates) if candidates else None

    def mobs_on_foothold(self, foothold_id: int) -> tuple[MapMobSpawn, ...]:
        """绑定到指定平台的所有刷怪点。"""
        return tuple(m for m in self.mobs if m.foothold_id == foothold_id)

    def to_coordinate(self, x: int, y: int) -> Coordinate:
        """把地图坐标包装成带 `system="map"` 的 `Coordinate`（硬约束 3）。"""
        return Coordinate(x=int(x), y=int(y), system=SYSTEM_MAP)

    def summary(self) -> str:
        """人类可读摘要（供 CLI 验证用）。"""
        mm = self.minimap
        mini = (
            f"{mm.width}x{mm.height} @ mag={mm.magnification} "
            f"(canvas {mm.canvas_width}x{mm.canvas_height}, scale={mm.scale:.0f})"
            if mm is not None
            else "缺失"
        )
        return (
            f"地图 {self.map_id}\n"
            f"  平台(footholds): {len(self.footholds)}"
            f"（可站立 {len(self.standable_footholds)}）\n"
            f"  梯绳(ladderRopes): {len(self.ladder_ropes)}\n"
            f"  刷怪点(mobs): {len(self.mobs)}\n"
            f"  传送门(portals): {len(self.portals)}\n"
            f"  小地图: {mini}"
        )


#: foothold 允许的字段（其余记入 unknown_fields）。
_FOOTHOLD_KEYS: Final[set[str]] = {
    "id", "next", "prev", "piece", "x1", "x2", "y1", "y2", "layerId", "groupId",
}
#: ladderRope 允许的字段。
_LADDER_KEYS: Final[set[str]] = {"id", "x", "y1", "y2", "isLadder", "page", "uf", "_raw"}
#: mob 允许的字段。
_MOB_KEYS: Final[set[str]] = {
    "index", "id", "x", "y", "footholdId", "walkAreaX1", "walkAreaX2",
    "hidden", "flip", "mobTime", "_raw",
}
#: portal 允许的字段。
_PORTAL_KEYS: Final[set[str]] = {"index", "portalName", "toName", "type", "toMap", "x", "y", "_raw"}


class MapDataLoader:
    """从 `maps_json` 目录加载地图数据。

    用法::

        loader = MapDataLoader()                 # 默认 ${MAPLEPILOT_REFERENCE_ROOT}/QQ/maps_json
        data = loader.load(100000000)
        print(data.summary())
    """

    def __init__(self, maps_dir: Path | str | None = None) -> None:
        self._maps_dir = Path(DEFAULT_MAPS_DIR if maps_dir is None else maps_dir)

    @property
    def maps_dir(self) -> Path:
        """地图数据目录。"""
        return self._maps_dir

    def path_for(self, map_id: int) -> Path:
        """指定地图 ID 对应的 JSON 路径。"""
        return self._maps_dir / f"{int(map_id)}.json"

    def exists(self, map_id: int) -> bool:
        """该地图数据是否存在。"""
        return self.path_for(map_id).is_file()

    def list_map_ids(self) -> tuple[int, ...]:
        """列出目录下所有可用地图 ID（升序）。"""
        if not self._maps_dir.is_dir():
            return ()
        ids: list[int] = []
        for path in self._maps_dir.glob("*.json"):
            stem = path.stem
            if stem.isdigit():
                ids.append(int(stem))
        return tuple(sorted(ids))

    def load(self, map_id: int) -> MapData:
        """加载并解析一张地图。"""
        path = self.path_for(map_id)
        if not path.is_file():
            raise MapDataError(f"地图数据不存在：{path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            raise MapDataError(f"读取地图数据失败：{path}：{exc}") from exc
        except json.JSONDecodeError as exc:
            raise MapDataError(f"地图数据不是合法 JSON：{path}：{exc}") from exc
        if not isinstance(raw, dict):
            raise MapDataError(f"地图数据顶层必须是对象：{path}")
        return self._parse(int(map_id), raw, path)

    def _parse(self, map_id: int, raw: dict[str, Any], path: Path) -> MapData:
        unknown: set[str] = set()
        footholds = self._parse_footholds(raw.get("footholds"), unknown)
        ladders = self._parse_ladders(raw.get("ladderRopes"), unknown)
        mobs = self._parse_mobs(raw.get("mobs"), unknown)
        portals = self._parse_portals(raw.get("portals"), unknown)
        minimap = self._parse_minimap(raw.get("miniMap"))
        vr = self._parse_vr_bounds(raw.get("mapInfo"))
        if unknown:
            LOGGER.warning("地图 %s 存在未识别字段：%s", map_id, sorted(unknown))
        return MapData(
            map_id=map_id,
            footholds=footholds,
            ladder_ropes=ladders,
            mobs=mobs,
            portals=portals,
            minimap=minimap,
            vr_bounds=vr,
            unknown_fields=tuple(sorted(unknown)),
            source_path=str(path),
        )

    # ---------- 各段解析 ----------

    def _parse_footholds(
        self, payload: Any, unknown: set[str]
    ) -> tuple[MapFoothold, ...]:
        if payload is None:
            return ()
        # 实测：footholds 是对象（字典），键为 id 字符串。
        if isinstance(payload, dict):
            items = list(payload.values())
        elif isinstance(payload, list):
            items = payload
        else:
            raise MapDataError(f"footholds 必须是对象或数组，实际：{type(payload).__name__}")
        result: list[MapFoothold] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            unknown.update(_known_keys(item, _FOOTHOLD_KEYS))
            try:
                result.append(MapFoothold(
                    id=_require_int(item, "id", where="foothold"),
                    x1=_require_int(item, "x1", where="foothold"),
                    y1=_require_int(item, "y1", where="foothold"),
                    x2=_require_int(item, "x2", where="foothold"),
                    y2=_require_int(item, "y2", where="foothold"),
                    next=_optional_int(item, "next"),
                    prev=_optional_int(item, "prev"),
                    layer_id=_optional_int(item, "layerId") or 0,
                    group_id=_optional_int(item, "groupId") or 0,
                    piece=_optional_int(item, "piece") or 0,
                ))
            except MapDataError as exc:
                LOGGER.warning("跳过一条非法 foothold：%s", exc)
        return tuple(result)

    def _parse_ladders(
        self, payload: Any, unknown: set[str]
    ) -> tuple[MapLadderRope, ...]:
        if payload is None:
            return ()
        if isinstance(payload, list):
            items: list[Any] = list(payload)
        elif isinstance(payload, dict):
            items = list(payload.values())
        else:
            raise MapDataError(
                f"ladderRopes 必须是数组或对象，实际：{type(payload).__name__}"
            )
        result: list[MapLadderRope] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            unknown.update(_known_keys(item, _LADDER_KEYS))
            try:
                result.append(MapLadderRope(
                    id=_require_int(item, "id", where="ladderRope"),
                    x=_require_int(item, "x", where="ladderRope"),
                    y1=_require_int(item, "y1", where="ladderRope"),
                    y2=_require_int(item, "y2", where="ladderRope"),
                    is_ladder=bool(item.get("isLadder", False)),
                ))
            except MapDataError as exc:
                LOGGER.warning("跳过一条非法 ladderRope：%s", exc)
        return tuple(result)

    def _parse_mobs(self, payload: Any, unknown: set[str]) -> tuple[MapMobSpawn, ...]:
        if payload is None:
            return ()
        if not isinstance(payload, list):
            raise MapDataError(f"mobs 必须是数组，实际：{type(payload).__name__}")
        result: list[MapMobSpawn] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            unknown.update(_known_keys(item, _MOB_KEYS))
            try:
                result.append(MapMobSpawn(
                    id=_require_int(item, "id", where="mob"),
                    x=_require_int(item, "x", where="mob"),
                    y=_require_int(item, "y", where="mob"),
                    foothold_id=_optional_int(item, "footholdId"),
                    walk_x1=_optional_int(item, "walkAreaX1"),
                    walk_x2=_optional_int(item, "walkAreaX2"),
                    hidden=bool(item.get("hidden", False)),
                    flip=bool(item.get("flip", False)),
                    mob_time=_optional_int(item, "mobTime") or 0,
                ))
            except MapDataError as exc:
                LOGGER.warning("跳过一条非法 mob：%s", exc)
        return tuple(result)

    def _parse_portals(self, payload: Any, unknown: set[str]) -> tuple[MapPortal, ...]:
        if payload is None:
            return ()
        if not isinstance(payload, list):
            raise MapDataError(f"portals 必须是数组，实际：{type(payload).__name__}")
        result: list[MapPortal] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            unknown.update(_known_keys(item, _PORTAL_KEYS))
            try:
                result.append(MapPortal(
                    name=str(item.get("portalName", "")),
                    x=_require_int(item, "x", where="portal"),
                    y=_require_int(item, "y", where="portal"),
                    type=_optional_int(item, "type") or 0,
                    to_map=_optional_int(item, "toMap") or 999999999,
                    to_name=str(item.get("toName", "")),
                ))
            except MapDataError as exc:
                LOGGER.warning("跳过一条非法 portal：%s", exc)
        return tuple(result)

    def _parse_minimap(self, payload: Any) -> MapMiniMapMeta | None:
        if not isinstance(payload, dict):
            return None
        width = _optional_int(payload, "width")
        height = _optional_int(payload, "height")
        if width is None or height is None or width <= 0 or height <= 0:
            return None
        mag = _optional_int(payload, "magnification")
        return MapMiniMapMeta(
            width=width,
            height=height,
            center_x=_optional_int(payload, "centerX") or 0,
            center_y=_optional_int(payload, "centerY") or 0,
            magnification=DEFAULT_MAGNIFICATION if mag is None else mag,
            has_canvas=bool(payload.get("canvas")),
        )

    def _parse_vr_bounds(self, payload: Any) -> tuple[int, int, int, int] | None:
        if not isinstance(payload, dict):
            return None
        left = _optional_int(payload, "VRLeft")
        top = _optional_int(payload, "VRTop")
        right = _optional_int(payload, "VRRight")
        bottom = _optional_int(payload, "VRBottom")
        if None in (left, top, right, bottom):
            return None
        assert left is not None and top is not None and right is not None and bottom is not None
        return (left, top, right, bottom)


def load_map_data(map_id: int, *, maps_dir: Path | str | None = None) -> MapData:
    """便捷函数：加载一张地图。"""
    return MapDataLoader(maps_dir).load(map_id)


def _main(argv: list[str] | None = None) -> int:
    """CLI：打印地图摘要，用于验证数据读取正确。"""
    import sys

    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("用法：python -m spatial.map_data <mapId> [mapId ...]", file=sys.stderr)
        return 2
    loader = MapDataLoader()
    exit_code = 0
    for token in args:
        try:
            map_id = int(token)
        except ValueError:
            print(f"地图 ID 必须是整数：{token}", file=sys.stderr)
            exit_code = 2
            continue
        try:
            data = loader.load(map_id)
        except MapDataError as exc:
            print(f"加载失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(data.summary())
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_main())
