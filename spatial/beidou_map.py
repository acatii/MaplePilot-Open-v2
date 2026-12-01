"""参考数据源客户端地图数据 -> MaplePilot `MapData` 格式转换器。

背景
----
YOUR_CLIENT_TITLE 的 `.wz` 被私有加密读不出；参考数据源客户端 `Reference-Client` 的
`Data/` 是**未加密的标准 WZ img**，已由 `tools/beidou_extract.py` 全量导出到
`knowledge/maps/beidou_raw/`。

本模块负责把参考数据源的**三层嵌套**结构转成项目内部统一的 `MapData`。

两种格式的差异（实测 2026-11-29）
--------------------------------
参考数据源 `foothold` 是三层嵌套，段 id 在**最内层的键**上::

    {"1": {"66": {"1": {"x1": 410, "y1": -782, "x2": 476, "y2": -785,
                      "prev": 32, "next": 2}}}}
     layerId groupId  segId

而 `maps_json` 是扁平字典，段 id 在**条目的 `id` 字段**上::

    {"35": {"id": 35, "x1": -506, ..., "layerId": 1, "groupId": 0}}

**坐标系约定：两者完全一致，无需任何 Y 轴翻转。**

这不是推测，是实测结论：

- 魔法密林 101020000：1110 段平台逐个 id、逐个坐标字段比对，**0 处不同**；
- Y 轴方向用 canvas 投影验证：`flip_y=False` 时 2220/2220 个端点全部落在
  canvas 内容区内（100%），`flip_y=True` 时 274 个点越界（87.6%）。
  **竖条地图能区分方向，横条地图两种 flip 都在界内，故必须用竖条判定。**

字段名映射
----------
参考数据源用 WZ 原生名，`maps_json` 用转换后的名字：

| 参考数据源 | maps_json | 说明 |
|---|---|---|
| `portal[].pn` | `portals[].portalName` | 传送门名 |
| `portal[].pt` | `portals[].type` | 传送门类型 |
| `portal[].tm` | `portals[].toMap` | 目标地图 |
| `portal[].tn` | `portals[].toName` | 目标门名 |
| `ladderRope[].l` | `ladderRopes[].isLadder` | 0=绳, 非0=梯 |
| `life[]` (type=m) | `mobs[]` | 只取怪物，NPC 丢弃 |
| `miniMap.mag` | `miniMap.magnification` | 放大级别 |
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Final

from spatial.map_data import MapData, MapDataError, MapDataLoader

LOGGER = logging.getLogger(__name__)

#: 参考数据源提取产物的默认根目录（由 tools/beidou_extract.py 生成）。
DEFAULT_BEIDOU_DIR: Final[Path] = Path("knowledge/maps/beidou_raw")

#: 传送门 `tm` 的哨兵值：表示不跨地图。
_SAME_MAP_SENTINEL: Final[int] = 999999999

#: `life` 节点里表示"怪物"的 type 值。
_LIFE_TYPE_MOB: Final[str] = "m"


class BeidouDataError(MapDataError):
    """参考数据源数据格式异常。"""


def _as_int(value: Any, *, default: int = 0) -> int:
    """尽力把 WZ 值转成 int（WZ 里可能是 float）。"""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _opt_int(value: Any) -> int | None:
    """字段缺失返回 None；存在则转 int（0 是合法值，不能当缺失）。"""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def flatten_footholds(payload: Any) -> list[dict[str, Any]]:
    """把参考数据源的三层嵌套 foothold 展开成 `maps_json` 的扁平条目列表。

    参考数据源结构::

        {layerId: {groupId: {segId: {x1,y1,x2,y2,prev,next}}}}

    展开后每条都带上 `id` / `layerId` / `groupId`，与 `maps_json` 一致。
    """
    if not payload:
        return []
    if not isinstance(payload, dict):
        raise BeidouDataError(
            f"参考数据源 foothold 必须是嵌套字典，实际：{type(payload).__name__}"
        )

    result: list[dict[str, Any]] = []
    for layer_key, layer in payload.items():
        if not isinstance(layer, dict):
            continue
        layer_id = _as_int(layer_key)
        for group_key, group in layer.items():
            if not isinstance(group, dict):
                continue
            group_id = _as_int(group_key)
            for seg_key, seg in group.items():
                if not isinstance(seg, dict):
                    continue
                if "x1" not in seg or "y1" not in seg:
                    continue
                result.append({
                    "id": _as_int(seg_key),
                    "x1": _as_int(seg.get("x1")),
                    "y1": _as_int(seg.get("y1")),
                    "x2": _as_int(seg.get("x2")),
                    "y2": _as_int(seg.get("y2")),
                    "prev": _as_int(seg.get("prev"), default=0),
                    "next": _as_int(seg.get("next"), default=0),
                    "piece": _as_int(seg.get("piece"), default=0),
                    "layerId": layer_id,
                    "groupId": group_id,
                })
    return result


def flatten_ladders(payload: Any) -> list[dict[str, Any]]:
    """把参考数据源 `ladderRope` 转成 `maps_json` 的扁平条目列表。

    参考数据源::

        {"1": {"l": 0, "uf": 1, "x": -53, "y1": -1014, "y2": -820, "page": 2}}

    `l=0` 是绳，非 0 是梯。
    """
    if not payload:
        return []
    if not isinstance(payload, dict):
        raise BeidouDataError(
            f"参考数据源 ladderRope 必须是字典，实际：{type(payload).__name__}"
        )

    result: list[dict[str, Any]] = []
    for key, item in payload.items():
        if not isinstance(item, dict):
            continue
        result.append({
            "id": _as_int(key),
            "x": _as_int(item.get("x")),
            "y1": _as_int(item.get("y1")),
            "y2": _as_int(item.get("y2")),
            "isLadder": bool(_as_int(item.get("l"), default=0)),
            "page": _as_int(item.get("page"), default=0),
            "uf": _as_int(item.get("uf"), default=0),
        })
    return result


def flatten_portals(payload: Any) -> list[dict[str, Any]]:
    """把参考数据源 `portal` 转成 `maps_json` 的扁平条目列表。

    参考数据源用 WZ 原生短名 `pn/pt/tm/tn`，这里映射成长名。
    """
    if not payload:
        return []
    if not isinstance(payload, dict):
        raise BeidouDataError(
            f"参考数据源 portal 必须是字典，实际：{type(payload).__name__}"
        )

    result: list[dict[str, Any]] = []
    for key, item in payload.items():
        if not isinstance(item, dict):
            continue
        result.append({
            "index": _as_int(key),
            "portalName": str(item.get("pn") or ""),
            "type": _as_int(item.get("pt"), default=0),
            "toMap": _as_int(item.get("tm"), default=_SAME_MAP_SENTINEL),
            "toName": str(item.get("tn") or ""),
            "x": _as_int(item.get("x")),
            "y": _as_int(item.get("y")),
        })
    return result


def extract_mobs(life_payload: Any) -> list[dict[str, Any]]:
    """从参考数据源 `life` 里筛出怪物出生点（`type == "m"`）。

    `life` 同时含 NPC 与怪物，NPC 的 `type` 是 `"n"`，这里丢弃。
    保留 `footholdId` 与 `rx0/rx1`（巡逻范围），它们是数据自带的关键信息。
    """
    if not life_payload:
        return []
    if not isinstance(life_payload, dict):
        return []

    result: list[dict[str, Any]] = []
    for key, item in life_payload.items():
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "") != _LIFE_TYPE_MOB:
            continue
        result.append({
            "index": _as_int(key),
            "id": _as_int(item.get("id")),
            "x": _as_int(item.get("x")),
            "y": _as_int(item.get("y")),
            # 注意：不能用 `value or None`——0 是合法的巡逻边界值，
            # 用 or 会把 rx0=0 误判成"没有数据"。这里只在字段缺失时给 None。
            "footholdId": _opt_int(item.get("fh")),
            "walkAreaX1": _opt_int(item.get("rx0")),
            "walkAreaX2": _opt_int(item.get("rx1")),
            "hidden": bool(_as_int(item.get("hide"), default=0)),
            "flip": bool(_as_int(item.get("f"), default=0)),
            "mobTime": _as_int(item.get("mobTime"), default=0),
        })
    return result


def convert_minimap(payload: Any) -> dict[str, Any] | None:
    """把参考数据源 `miniMap` 转成 `maps_json` 的 `miniMap` 字段格式。"""
    if not payload or not isinstance(payload, dict):
        return None
    out: dict[str, Any] = {
        "width": _as_int(payload.get("width")),
        "height": _as_int(payload.get("height")),
        "centerX": _as_int(payload.get("centerX")),
        "centerY": _as_int(payload.get("centerY")),
        "magnification": _as_int(payload.get("mag"), default=4),
    }
    if payload.get("canvas_width"):
        out["canvasWidth"] = _as_int(payload.get("canvas_width"))
        out["canvasHeight"] = _as_int(payload.get("canvas_height"))
    return out


def convert_map(beidou_payload: dict[str, Any]) -> dict[str, Any]:
    """把参考数据源导出的单张地图 JSON 转成 `maps_json` 等价结构。

    转换后可直接交给现有的 `MapDataLoader._parse()`，不需要改解析器。
    """
    if not isinstance(beidou_payload, dict):
        raise BeidouDataError("参考数据源地图数据必须是字典")

    map_id_raw = beidou_payload.get("map_id")
    if map_id_raw is None:
        raise BeidouDataError("参考数据源地图数据缺少 map_id")

    out: dict[str, Any] = {}

    fh = flatten_footholds(beidou_payload.get("foothold"))
    if fh:
        out["footholds"] = {str(item["id"]): item for item in fh}

    ladders = flatten_ladders(beidou_payload.get("ladderRope"))
    if ladders:
        out["ladderRopes"] = ladders

    portals = flatten_portals(beidou_payload.get("portal"))
    if portals:
        out["portals"] = portals

    mobs = extract_mobs(beidou_payload.get("life"))
    if mobs:
        out["mobs"] = mobs

    mm = convert_minimap(beidou_payload.get("miniMap"))
    if mm:
        out["miniMap"] = mm

    info = beidou_payload.get("info")
    if isinstance(info, dict):
        # MapDataLoader 从 mapInfo 读 VR 边界
        out["mapInfo"] = {
            "VRLeft": _as_int(info.get("VRLeft")),
            "VRTop": _as_int(info.get("VRTop")),
            "VRRight": _as_int(info.get("VRRight")),
            "VRBottom": _as_int(info.get("VRBottom")),
            "mapName": str(info.get("mapName") or ""),
            "streetName": str(info.get("streetName") or ""),
        }

    return out


class BeidouMapLoader:
    """从参考数据源提取目录加载地图，返回项目内部的 `MapData`。

    用法::

        loader = BeidouMapLoader()
        data = loader.load(101020000)
        print(data.summary())

    与 `MapDataLoader` 的区别：数据源不同（参考数据源 vs maps_json），
    但产出是同一种 `MapData`，下游代码无需区分。
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(DEFAULT_BEIDOU_DIR if root is None else root)

    @property
    def root(self) -> Path:
        """参考数据源提取产物根目录。"""
        return self._root

    @property
    def maps_dir(self) -> Path:
        """地图 JSON 目录。"""
        return self._root / "maps"

    def exists(self, map_id: int) -> bool:
        """该地图是否已提取。"""
        return (self.maps_dir / f"{map_id}.json").is_file()

    def list_map_ids(self) -> tuple[int, ...]:
        """列出已提取的地图 ID。"""
        if not self.maps_dir.is_dir():
            return ()
        ids: list[int] = []
        for path in self.maps_dir.glob("*.json"):
            try:
                ids.append(int(path.stem))
            except ValueError:
                continue
        return tuple(sorted(ids))

    def load(self, map_id: int) -> MapData:
        """加载一张地图，返回统一的 `MapData`。"""
        path = self.maps_dir / f"{map_id}.json"
        if not path.is_file():
            raise BeidouDataError(
                f"参考数据源数据里没有地图 {map_id}：{path}（请先运行 "
                f"python -m tools.beidou_extract maps --ids {map_id}）"
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BeidouDataError(f"读取 {path} 失败：{exc}") from exc

        converted = convert_map(raw)
        # 复用现有解析器：转换后的结构就是 maps_json 格式
        parser = MapDataLoader(self.maps_dir)
        return parser._parse(map_id, converted, path)  # noqa: SLF001


def load_beidou_map(
    map_id: int, *, root: Path | str | None = None
) -> MapData:
    """便捷函数：从参考数据源数据加载一张地图。"""
    return BeidouMapLoader(root).load(map_id)
