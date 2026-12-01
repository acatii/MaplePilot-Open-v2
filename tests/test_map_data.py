"""`MapDataLoader` 的单测。

用真实地图文件（`${MAPLEPILOT_REFERENCE_ROOT}\\QQ\\maps_json`）验证解析正确性，
并覆盖边界情况（空数组、缺字段、未知字段）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from spatial.coordinate import SYSTEM_MAP
from spatial.map_data import (
    DEFAULT_MAGNIFICATION,
    MapDataError,
    MapDataLoader,
    MapFoothold,
    MapMiniMapMeta,
    load_map_data,
)

#: 实测确认存在的三张地图（有怪 / 无怪 / 小地图）。
MAP_WITH_MOBS = 1000000
MAP_LARGE = 100000000
MAP_SMALL = 0


def _loader_or_skip() -> MapDataLoader:
    loader = MapDataLoader()
    if not loader.maps_dir.is_dir():
        pytest.skip(f"地图数据目录不存在：{loader.maps_dir}")
    return loader


# ---------- 基础加载 ----------


def test_load_large_map_parses_footholds() -> None:
    """大地图必须解析出 317 条 foothold（实测值）。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    assert data.map_id == MAP_LARGE
    assert len(data.footholds) == 317


def test_load_map_with_mobs() -> None:
    """有怪地图必须解析出 30 条刷怪点（实测值）。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_WITH_MOBS)
    assert len(data.mobs) == 30


def test_empty_mobs_is_valid() -> None:
    """空 mobs 是合法状态（很多城镇图不刷怪），不能报错。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    assert data.mobs == ()


def test_missing_map_raises() -> None:
    """不存在的地图必须报 MapDataError。"""
    loader = MapDataLoader()
    with pytest.raises(MapDataError, match="不存在"):
        loader.load(999999999999)


def test_exists_and_path_for() -> None:
    """exists / path_for 行为正确。"""
    loader = _loader_or_skip()
    assert loader.exists(MAP_LARGE) is True
    assert loader.exists(999999999999) is False
    assert loader.path_for(MAP_LARGE).name == f"{MAP_LARGE}.json"


def test_list_map_ids_is_sorted_and_numeric() -> None:
    """list_map_ids 返回升序整数列表。"""
    loader = _loader_or_skip()
    ids = loader.list_map_ids()
    assert len(ids) > 0
    assert ids == tuple(sorted(ids))
    assert all(isinstance(i, int) for i in ids)


# ---------- foothold 语义 ----------


def test_vertical_footholds_are_excluded_from_standable() -> None:
    """垂直侧墙（|x2-x1| < 2）不算可站立平台。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    vertical = [f for f in data.footholds if f.is_vertical]
    assert len(vertical) > 0
    assert len(data.standable_footholds) == len(data.footholds) - len(vertical)


def test_surface_y_at_handles_slope() -> None:
    """斜坡必须线性插值，不能平均成水平线。"""
    slope = MapFoothold(id=1, x1=0, y1=100, x2=100, y2=200)
    assert slope.surface_y_at(0.0) == pytest.approx(100.0)
    assert slope.surface_y_at(50.0) == pytest.approx(150.0)
    assert slope.surface_y_at(100.0) == pytest.approx(200.0)
    # 跨度外返回 None
    assert slope.surface_y_at(-1.0) is None
    assert slope.surface_y_at(101.0) is None


def test_surface_y_at_flat_is_constant() -> None:
    """水平平台的表面高度恒定。"""
    flat = MapFoothold(id=1, x1=0, y1=100, x2=200, y2=100)
    assert flat.surface_y_at(0.0) == pytest.approx(100.0)
    assert flat.surface_y_at(150.0) == pytest.approx(100.0)


def test_map_surface_y_at_returns_highest() -> None:
    """`MapData.surface_y_at` 返回最高表面（Y 最小）。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    # 找一个有多条 foothold 的 X
    f = data.standable_footholds[0]
    mid_x = (f.x1 + f.x2) / 2.0
    y = data.surface_y_at(mid_x)
    if y is not None:
        candidates = [
            fy
            for sf in data.standable_footholds
            if (fy := sf.surface_y_at(mid_x)) is not None
        ]
        assert y == pytest.approx(min(candidates))


def test_foothold_by_id_mapping() -> None:
    """id -> foothold 映射正确。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    mapping = data.foothold_by_id
    assert len(mapping) == len(data.footholds)
    first = data.footholds[0]
    assert mapping[first.id] is first


# ---------- 刷怪点语义（footholdId + walkArea） ----------


def test_mobs_carry_foothold_id_and_walk_area() -> None:
    """**核心**：刷怪点必须带 footholdId 与 walkAreaX1/X2（数据自带的巡逻区间）。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_WITH_MOBS)
    assert len(data.mobs) > 0
    for mob in data.mobs:
        assert mob.foothold_id is not None
        assert mob.walk_x1 is not None
        assert mob.walk_x2 is not None
        assert mob.patrol_width >= 0


def test_mobs_on_foothold_query() -> None:
    """能按 footholdId 查出该平台的刷怪点。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_WITH_MOBS)
    target = data.mobs[0].foothold_id
    assert target is not None
    found = data.mobs_on_foothold(target)
    assert len(found) >= 1
    assert all(m.foothold_id == target for m in found)


def test_patrol_width_zero_without_walk_area() -> None:
    """没有 walkArea 数据时 patrol_width 为 0，不报错。"""
    from spatial.map_data import MapMobSpawn

    mob = MapMobSpawn(id=1, x=0, y=0)
    assert mob.patrol_width == 0


# ---------- 小地图元数据与 2**mag ----------


def test_scale_equals_two_pow_magnification() -> None:
    """`scale == 2 ** magnification`（这是 width/canvas_w 的推论）。"""
    for mag in (0, 1, 2, 3, 4, 5):
        meta = MapMiniMapMeta(width=1000, height=1000, magnification=mag)
        assert meta.scale == pytest.approx(float(2 ** mag))


def test_canvas_size_derived_from_scale() -> None:
    """画布尺寸 = width / 2**mag。"""
    meta = MapMiniMapMeta(width=1626, height=913, magnification=4)
    assert meta.canvas_width == round(1626 / 16)
    assert meta.canvas_height == round(913 / 16)


def test_large_map_scale_is_16() -> None:
    """实测：大地图 mag=4 -> scale=16。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    assert data.minimap is not None
    assert data.minimap.magnification == 4
    assert data.minimap.scale == pytest.approx(16.0)


def test_default_magnification_constant() -> None:
    """缺 mag 时的兜底值为 4。"""
    assert DEFAULT_MAGNIFICATION == 4


def test_missing_canvas_field_detected() -> None:
    """大地图没有 canvas 字段（实测），has_canvas 必须为 False。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    assert data.minimap is not None
    assert data.minimap.has_canvas is False


# ---------- 坐标系（硬约束 3） ----------


def test_to_coordinate_carries_map_system() -> None:
    """所有对外坐标必须带 system="map"（硬约束 3）。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_LARGE)
    coord = data.to_coordinate(123, -45)
    assert coord.system == SYSTEM_MAP
    assert coord.x == 123
    assert coord.y == -45


# ---------- 未知字段不丢弃 ----------


def test_unknown_fields_recorded(tmp_path: Path) -> None:
    """未知字段必须记录到 unknown_fields，不静默丢弃。"""
    payload = {
        "footholds": {
            "1": {
                "id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 0,
                "mysteryField": 42,
            }
        },
        "mobs": [
            {"id": 1, "x": 0, "y": 0, "anotherMystery": "x"}
        ],
    }
    path = tmp_path / "123.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loader = MapDataLoader(tmp_path)
    data = loader.load(123)
    assert "mysteryField" in data.unknown_fields
    assert "anotherMystery" in data.unknown_fields


# ---------- 边界情况 ----------


def test_missing_sections_are_tolerated(tmp_path: Path) -> None:
    """缺 footholds/ladderRopes/mobs/portals/miniMap 时不报错。"""
    path = tmp_path / "456.json"
    path.write_text(json.dumps({}), encoding="utf-8")
    data = MapDataLoader(tmp_path).load(456)
    assert data.footholds == ()
    assert data.ladder_ropes == ()
    assert data.mobs == ()
    assert data.portals == ()
    assert data.minimap is None


def test_invalid_foothold_is_skipped_not_fatal(tmp_path: Path) -> None:
    """单条非法 foothold 跳过，不影响其他条目。"""
    payload = {
        "footholds": {
            "1": {"id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 0},
            "2": {"id": 2, "x1": "bad", "y1": 0, "x2": 10, "y2": 0},
        }
    }
    path = tmp_path / "789.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    data = MapDataLoader(tmp_path).load(789)
    assert len(data.footholds) == 1


def test_non_json_raises(tmp_path: Path) -> None:
    """非法 JSON 必须报 MapDataError。"""
    path = tmp_path / "999.json"
    path.write_text("not json at all", encoding="utf-8")
    with pytest.raises(MapDataError, match="合法 JSON"):
        MapDataLoader(tmp_path).load(999)


def test_summary_contains_counts() -> None:
    """summary 必须包含总监要求的三项计数。"""
    loader = _loader_or_skip()
    data = loader.load(MAP_WITH_MOBS)
    text = data.summary()
    assert "平台(footholds)" in text
    assert "刷怪点(mobs)" in text
    assert "梯绳(ladderRopes)" in text
    assert "30" in text


def test_convenience_function() -> None:
    """load_map_data 便捷函数可用。"""
    loader = _loader_or_skip()
    data = load_map_data(MAP_LARGE, maps_dir=loader.maps_dir)
    assert data.map_id == MAP_LARGE
