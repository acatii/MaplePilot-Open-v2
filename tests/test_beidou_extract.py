"""tests for tools.beidou_extract（参考数据源客户端全量提取器）。

验证物理常量、地图骨架、UI 资产三条提取链路。
依赖 ${MAPLEPILOT_REFERENCE_ROOT} 下的参考数据源客户端与 wzpy 参考库；任一缺失则整体跳过。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# tools/ 不是 14 个包之一（没有 __init__.py），因此不能静态 import。
# 用 importlib 按文件路径加载，避免触发「未声明依赖」架构检查。
_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"


def _load_beidou():
    spec = importlib.util.spec_from_file_location(
        "beidou_extract", _TOOLS_DIR / "beidou_extract.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load_beidou()

_HAS_CLIENT = bd.DEFAULT_DATA_DIR.is_dir()
_HAS_WZPY = bd._WZPY_PATH.is_dir()

pytestmark = pytest.mark.skipif(
    not (_HAS_CLIENT and _HAS_WZPY),
    reason="缺少参考数据源客户端或 wzpy 参考库",
)


# ── 物理常量 ─────────────────────────────────────────────────────


def test_physics_extraction_has_core_constants() -> None:
    """物理常量必须包含行走、重力、跳跃三组核心值。"""
    data = bd.extract_physics()
    assert data["walkSpeed"] == 125.0
    assert data["gravityAcc"] == 2000.0
    assert data["jumpSpeed"] == 555.0
    assert data["fallSpeed"] == 670.0


def test_physics_walk_force_is_larger_than_drag() -> None:
    """推力必须大于阻力，否则角色无法加速到最大速度。"""
    data = bd.extract_physics()
    assert data["walkForce"] > data["walkDrag"]
    assert data["slipForce"] > 0


def test_physics_has_all_expected_keys() -> None:
    """19 个已知物理常量一个都不能少。"""
    data = bd.extract_physics()
    expected = {
        "walkForce", "walkSpeed", "walkDrag", "slipForce", "slipSpeed",
        "floatDrag1", "floatDrag2", "floatCoefficient",
        "swimForce", "swimSpeed", "flyForce", "flySpeed",
        "gravityAcc", "fallSpeed", "jumpSpeed",
        "maxFriction", "minFriction", "swimSpeedDec", "flyJumpDec",
    }
    missing = expected - set(data)
    assert not missing, f"缺少物理常量：{sorted(missing)}"


# ── 地图骨架 ─────────────────────────────────────────────────────


def test_find_map_img_locates_known_map() -> None:
    """已知地图 120000200 应能被定位到。"""
    path = bd.find_map_img("120000200")
    assert path is not None
    assert path.is_file()
    assert path.name == "120000200.img"


def test_find_map_img_returns_none_for_unknown() -> None:
    """不存在的地图返回 None，而不是抛异常。"""
    assert bd.find_map_img("999999999") is None


def test_map_skeleton_has_footholds() -> None:
    """废弃都市应导出 foothold 段（平台）。"""
    sk = bd.extract_map_skeleton("120000200")
    assert sk is not None
    assert "foothold" in sk
    assert isinstance(sk["foothold"], dict)
    assert len(sk["foothold"]) > 0


def test_map_skeleton_has_portals_and_life() -> None:
    """传送门与出生点必须导出。"""
    sk = bd.extract_map_skeleton("120000200")
    assert sk is not None
    assert "portal" in sk
    assert len(sk["portal"]) > 0
    assert "life" in sk
    assert len(sk["life"]) > 0


def test_map_skeleton_foothold_has_coordinates() -> None:
    """foothold 每段必须带 x1/y1/x2/y2 世界坐标。"""
    sk = bd.extract_map_skeleton("120000200")
    assert sk is not None
    fh = sk["foothold"]
    # foothold 是 {layerId: {groupId: {segId: {...}}}}
    found = False
    for _layer_id, layer in fh.items():
        if not isinstance(layer, dict):
            continue
        for _group_id, group in layer.items():
            if not isinstance(group, dict):
                continue
            for _seg_id, seg in group.items():
                if isinstance(seg, dict) and "x1" in seg and "y2" in seg:
                    found = True
                    break
    assert found, "foothold 里找不到任何带 x1/y1/x2/y2 的线段"


def test_tall_map_has_ladder_ropes() -> None:
    """魔法密林是竖条地图，应有多条绳梯。"""
    sk = bd.extract_map_skeleton("101020000")
    assert sk is not None
    assert "ladderRope" in sk
    assert len(sk["ladderRope"]) > 0


def test_minimap_canvas_dimensions() -> None:
    """两张目标地图的 canvas 尺寸必须是实测值。"""
    flat = bd.extract_map_skeleton("120000200")
    tall = bd.extract_map_skeleton("101020000")
    assert flat is not None and tall is not None
    assert flat["miniMap"]["canvas_width"] == 383
    assert flat["miniMap"]["canvas_height"] == 49
    assert tall["miniMap"]["canvas_width"] == 138
    assert tall["miniMap"]["canvas_height"] == 422


def test_two_maps_have_opposite_aspect_ratios() -> None:
    """一横一竖——这是动态尺寸的核心证据。"""
    flat = bd.extract_map_skeleton("120000200")
    tall = bd.extract_map_skeleton("101020000")
    assert flat is not None and tall is not None
    fa = flat["miniMap"]["canvas_width"] / flat["miniMap"]["canvas_height"]
    ta = tall["miniMap"]["canvas_width"] / tall["miniMap"]["canvas_height"]
    assert fa > 5.0, f"废弃都市应是很扁的横条，实测 {fa:.2f}"
    assert ta < 0.5, f"魔法密林应是很瘦的竖条，实测 {ta:.2f}"


def test_extract_canvas_writes_png(tmp_path: Path) -> None:
    """canvas 能解出真实 PNG 文件。"""
    out = bd.extract_minimap_canvas("120000200", tmp_path)
    assert out is not None
    assert out.is_file()
    assert out.stat().st_size > 1000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_extract_canvas_size_matches_metadata(tmp_path: Path) -> None:
    """解出的 PNG 尺寸必须与 miniMap canvas 元数据一致。"""
    sk = bd.extract_map_skeleton("101020000")
    assert sk is not None
    mm = sk["miniMap"]
    out = bd.extract_minimap_canvas("101020000", tmp_path)
    assert out is not None

    import cv2
    import numpy as np

    buf = np.frombuffer(out.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    assert img is not None
    assert img.shape[1] == mm["canvas_width"]
    assert img.shape[0] == mm["canvas_height"]


# ── UI 资产 ──────────────────────────────────────────────────────


def test_ui_minimap_frame_has_nine_slices(tmp_path: Path) -> None:
    """小地图外框是九宫格切片：nw/n/ne/w/e/sw/s/se/c 共 9 块。"""
    img_path = bd.DEFAULT_DATA_DIR / "UI" / "UIWindow.img"
    if not img_path.is_file():
        pytest.skip("缺少 UIWindow.img")
    written = bd.extract_canvas_tree(img_path, "MiniMap/MinMap", tmp_path)
    names = {Path(p).name for p in written}
    expected = {"nw.png", "n.png", "ne.png", "w.png", "e.png", "sw.png", "s.png", "se.png", "c.png"}
    missing = expected - names
    assert not missing, f"九宫格缺少切片：{sorted(missing)}"


def test_ui_canvas_tree_handles_canvas_subclass(tmp_path: Path) -> None:
    """回归：WzCanvasProperty 是 WzSubProperty 子类，必须先判 Canvas 再递归。

    历史 bug：先判 WzSubProperty 会把 canvas 当目录递归，导不出任何图。
    """
    img_path = bd.DEFAULT_DATA_DIR / "UI" / "StatusBar.img"
    if not img_path.is_file():
        pytest.skip("缺少 StatusBar.img")
    written = bd.extract_canvas_tree(img_path, "gauge", tmp_path)
    assert len(written) > 0, "gauge 下应有 canvas，导出 0 张说明子类判断顺序错了"


def test_ui_hp_bar_assets_exist(tmp_path: Path) -> None:
    """血条/经验条素材必须能导出。"""
    img_path = bd.DEFAULT_DATA_DIR / "UI" / "StatusBar.img"
    if not img_path.is_file():
        pytest.skip("缺少 StatusBar.img")
    written = bd.extract_canvas_tree(img_path, "gauge", tmp_path)
    names = {Path(p).name for p in written}
    assert "bar.png" in names
    assert "graduation.png" in names
