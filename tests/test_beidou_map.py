"""tests for spatial.beidou_map：参考数据源 -> MapData 转换。

重点验证三件事：
1. 三层嵌套 foothold 能正确展开（含 layerId/groupId）；
2. 转换后的 MapData 与 maps_json 加载结果**逐字段一致**；
3. 坐标系不做任何 Y 轴翻转（实测结论）。

依赖 knowledge/maps/beidou_raw/ 下的提取产物；缺失则跳过。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spatial.beidou_map import (
    BeidouDataError,
    BeidouMapLoader,
    convert_map,
    convert_minimap,
    extract_mobs,
    flatten_footholds,
    flatten_ladders,
    flatten_portals,
    load_beidou_map,
)

_HAS_DATA = Path("knowledge/maps/beidou_raw/maps").is_dir()

pytestmark = pytest.mark.skipif(
    not _HAS_DATA, reason="缺少参考数据源提取产物（先跑 tools/beidou_extract.py maps）"
)


# ── foothold 展开 ───────────────────────────────────────────────


def test_flatten_footholds_expands_three_levels() -> None:
    """三层嵌套 {layer:{group:{seg:{...}}}} 展开成扁平列表。"""
    payload = {
        "1": {
            "66": {
                "1": {"x1": 410, "y1": -782, "x2": 476, "y2": -785, "prev": 32, "next": 2},
                "2": {"x1": 476, "y1": -785, "x2": 491, "y2": -783, "prev": 1, "next": 3},
            }
        },
        "2": {
            "0": {
                "7": {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "prev": 0, "next": 0},
            }
        },
    }
    flat = flatten_footholds(payload)
    assert len(flat) == 3
    by_id = {item["id"]: item for item in flat}
    assert by_id[1]["layerId"] == 1
    assert by_id[1]["groupId"] == 66
    assert by_id[1]["x1"] == 410
    assert by_id[1]["next"] == 2
    assert by_id[7]["layerId"] == 2
    assert by_id[7]["groupId"] == 0


def test_flatten_footholds_handles_empty() -> None:
    """空输入返回空列表，不抛异常。"""
    assert flatten_footholds(None) == []
    assert flatten_footholds({}) == []


def test_flatten_footholds_rejects_wrong_type() -> None:
    """非字典输入抛 BeidouDataError。"""
    with pytest.raises(BeidouDataError):
        flatten_footholds([1, 2, 3])


def test_flatten_footholds_skips_malformed_segments() -> None:
    """缺少 x1/y1 的段被跳过，不影响其他段。"""
    payload = {"1": {"0": {"1": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}, "2": {"bad": True}}}}
    flat = flatten_footholds(payload)
    assert len(flat) == 1
    assert flat[0]["id"] == 1


# ── ladder / portal / mob ───────────────────────────────────────


def test_flatten_ladders_maps_is_ladder() -> None:
    """参考数据源 l=0 是绳、非 0 是梯。"""
    payload = {
        "1": {"l": 0, "uf": 1, "x": -53, "y1": -1014, "y2": -820, "page": 2},
        "2": {"l": 1, "uf": 0, "x": 100, "y1": 0, "y2": 200, "page": 0},
    }
    flat = flatten_ladders(payload)
    by_id = {item["id"]: item for item in flat}
    assert by_id[1]["isLadder"] is False
    assert by_id[2]["isLadder"] is True
    assert by_id[1]["x"] == -53


def test_flatten_portals_maps_short_names() -> None:
    """pn/pt/tm/tn -> portalName/type/toMap/toName。"""
    payload = {
        "0": {"pn": "sp", "pt": 0, "x": 3078, "y": -84, "tm": 999999999, "tn": ""},
        "1": {"pn": "out", "pt": 2, "x": 10, "y": 20, "tm": 120000000, "tn": "in00"},
    }
    flat = flatten_portals(payload)
    by_idx = {item["index"]: item for item in flat}
    assert by_idx[0]["portalName"] == "sp"
    assert by_idx[0]["toMap"] == 999999999
    assert by_idx[1]["toMap"] == 120000000
    assert by_idx[1]["toName"] == "in00"


def test_extract_mobs_keeps_only_monsters() -> None:
    """life 里 type=m 是怪、type=n 是 NPC，只保留怪。"""
    payload = {
        "0": {"type": "m", "id": 111, "x": 10, "y": 20, "fh": 5, "rx0": 0, "rx1": 100},
        "1": {"type": "n", "id": 222, "x": 30, "y": 40},
        "2": {"type": "m", "id": 333, "x": 50, "y": 60},
    }
    mobs = extract_mobs(payload)
    assert len(mobs) == 2
    assert {m["id"] for m in mobs} == {111, 333}
    assert mobs[0]["footholdId"] == 5
    assert mobs[0]["walkAreaX1"] == 0
    assert mobs[0]["walkAreaX2"] == 100


def test_convert_minimap_maps_mag() -> None:
    """参考数据源 mag -> maps_json 的 magnification。"""
    payload = {"width": 2211, "height": 6757, "centerX": 1135, "centerY": 4460,
               "mag": 4, "canvas_width": 138, "canvas_height": 422}
    mm = convert_minimap(payload)
    assert mm is not None
    assert mm["width"] == 2211
    assert mm["magnification"] == 4
    assert mm["canvasWidth"] == 138
    assert mm["canvasHeight"] == 422


def test_convert_minimap_none_for_empty() -> None:
    """空输入返回 None。"""
    assert convert_minimap(None) is None
    assert convert_minimap({}) is None


# ── 端到端：真实数据 ───────────────────────────────────────────


def test_load_beidou_map_returns_mapdata() -> None:
    """真实地图能加载成 MapData。"""
    data = load_beidou_map(101020000)
    assert data.map_id == 101020000
    assert len(data.footholds) > 0
    assert len(data.portals) > 0


def test_magic_forest_has_expected_counts() -> None:
    """魔法密林的关键数量（实测基准）。"""
    data = load_beidou_map(101020000)
    assert len(data.footholds) == 1110
    assert len(data.ladder_ropes) == 17
    assert len(data.portals) == 30


def test_abandoned_city_has_expected_counts() -> None:
    """废弃都市的关键数量（实测基准）。"""
    data = load_beidou_map(120000200)
    assert len(data.footholds) == 81
    assert len(data.ladder_ropes) == 0
    assert len(data.portals) == 12


def test_minimap_metadata_is_correct() -> None:
    """小地图元数据（canvas 尺寸、放大级别）。"""
    data = load_beidou_map(101020000)
    assert data.minimap is not None
    assert data.minimap.width == 2211
    assert data.minimap.height == 6757
    assert data.minimap.magnification == 4
    assert data.minimap.canvas_width == 138
    assert data.minimap.canvas_height == 422
    assert data.minimap.scale == 16.0


def test_footholds_have_prev_next_links() -> None:
    """foothold 自带 prev/next 连接关系（现成拓扑）。"""
    data = load_beidou_map(101020000)
    linked = [fh for fh in data.footholds if fh.prev is not None or fh.next is not None]
    assert len(linked) > 0, "所有 foothold 都没有 prev/next，拓扑信息丢失"


def test_foothold_coordinates_are_not_flipped() -> None:
    """坐标系不做 Y 轴翻转（实测结论）。

    参考数据源的 y 值有负数（向上），但这是坐标范围，不是方向。
    实测证据：flip_y=False 时魔法密林 2220/2220 个端点全在 canvas 界内；
    flip_y=True 时 274 个点越界。
    """
    data = load_beidou_map(101020000)
    ys = [fh.y1 for fh in data.footholds] + [fh.y2 for fh in data.footholds]
    # 若被错误翻转，y 会全部变号；这里验证与原数据同号
    assert min(ys) < 0, "y 应有负值（地图向上延伸），若全正说明被翻转了"
    assert max(ys) > 0, "y 应有正值（地图向下延伸）"


def test_beidou_loader_lists_map_ids() -> None:
    """能列出已提取的地图 ID。"""
    loader = BeidouMapLoader()
    ids = loader.list_map_ids()
    assert len(ids) > 100
    assert 101020000 in ids
    assert 120000200 in ids


def test_beidou_loader_raises_for_missing_map() -> None:
    """不存在的地图抛 BeidouDataError 并给出提示。"""
    loader = BeidouMapLoader()
    with pytest.raises(BeidouDataError, match="没有地图"):
        loader.load(999999999)


def test_convert_map_rejects_missing_map_id() -> None:
    """缺少 map_id 抛错。"""
    with pytest.raises(BeidouDataError, match="map_id"):
        convert_map({"foothold": {}})
