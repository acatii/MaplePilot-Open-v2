"""tests for perception.canvas_library + template_locator（阶段 2 定位层）。

重点验证：
1. canvas 索引能正确建立（2188 张）；
2. **alpha 通道必须保留**（66% 透明，丢了会污染匹配）；
3. 定位器能精确找回小地图位置；
4. 未解包地图正确降级。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from perception.canvas_library import (
    CanvasLibrary,
    CanvasLibraryError,
)
from perception.image_io import decode_png_rgba
from perception.template_locator import (
    DEFAULT_MAX_HEIGHT_FRACTION,
    DEFAULT_MIN_CONFIDENCE,
    LocateResult,
    TemplateLocator,
    TemplateLocatorError,
    _masked_ncc,
    _to_gray,
)

_HAS_DATA = Path("knowledge/maps/beidou_raw/minimap").is_dir()

pytestmark = pytest.mark.skipif(
    not _HAS_DATA, reason="缺少参考数据源 canvas 数据"
)


# ── CanvasLibrary ───────────────────────────────────────────────


def test_library_loads_index() -> None:
    """能从 index.json 建立索引。"""
    lib = CanvasLibrary()
    assert lib.count > 2000, f"应加载 2000+ 张 canvas，实际 {lib.count}"


def test_library_has_known_maps() -> None:
    """两张验收地图必须在库里。"""
    lib = CanvasLibrary()
    assert lib.has(101000000)
    assert lib.has(103000000)


def test_library_entry_has_correct_dimensions() -> None:
    """元数据尺寸必须与实测一致。"""
    lib = CanvasLibrary()
    e = lib.entry(101000000)
    assert e.width == 179
    assert e.height == 322
    assert e.magnification == 4
    assert e.scale == 16.0


def test_library_load_preserves_alpha() -> None:
    """**关键**：canvas 必须带 alpha 通道。

    实测 101000000 有 66.1% 像素完全透明。丢弃 alpha 会让这些区域
    变成黑色，直接污染模板匹配（NCC 从 0.758 掉到 0.754 且峰值变钝）。
    """
    lib = CanvasLibrary()
    img = lib.load(101000000)
    assert img.ndim == 3
    assert img.shape[2] == 4, f"必须保留 alpha，实际 {img.shape}"
    alpha = img[:, :, 3]
    transparent = (alpha == 0).sum() / alpha.size
    assert transparent > 0.5, f"透明像素应占多数，实际 {transparent:.1%}"


def test_library_raises_for_missing_map() -> None:
    """不存在的图抛 KeyError。"""
    lib = CanvasLibrary()
    with pytest.raises(KeyError):
        lib.entry(999999999)


def test_library_raises_for_missing_dir(tmp_path: Path) -> None:
    """目录不存在且无索引时抛 CanvasLibraryError。"""
    lib = CanvasLibrary(tmp_path)
    with pytest.raises(CanvasLibraryError):
        lib.has(1)


# ── decode_png_rgba ─────────────────────────────────────────────


def test_decode_png_rgba_keeps_four_channels() -> None:
    """decode_png_rgba 返回 4 通道。"""
    path = Path("knowledge/maps/beidou_raw/minimap/101000000.png")
    if not path.is_file():
        pytest.skip("缺少 canvas PNG")
    img = decode_png_rgba(path.read_bytes())
    assert img.shape[2] == 4
    assert img.dtype == np.uint8


def test_decode_png_rgba_matches_cv2_modulo_channel_order() -> None:
    """自研解码结果必须与 cv2 一致（注意通道序不同）。

    cv2 的 IMREAD_UNCHANGED 返回 **BGRA**，本项目统一用 **RGBA**。
    两者都对，只是通道顺序不同；alpha 通道位置相同（第 4 个）。
    """
    path = Path("knowledge/maps/beidou_raw/minimap/101000000.png")
    if not path.is_file():
        pytest.skip("缺少 canvas PNG")
    raw = path.read_bytes()
    ours = decode_png_rgba(raw)
    theirs = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert ours.shape == theirs.shape
    # RGB 与 BGR 互换后应完全相等
    assert np.array_equal(ours[:, :, :3], theirs[:, :, 2::-1]), "RGB 通道内容不一致"
    assert np.array_equal(ours[:, :, 3], theirs[:, :, 3]), "alpha 通道不一致"


# ── 辅助函数 ───────────────────────────────────────────────────


def test_to_gray_handles_all_channel_counts() -> None:
    """灰度转换接受 1/3/4 通道。"""
    assert _to_gray(np.zeros((10, 10), np.uint8)).shape == (10, 10)
    assert _to_gray(np.zeros((10, 10, 1), np.uint8)).shape == (10, 10)
    assert _to_gray(np.zeros((10, 10, 3), np.uint8)).shape == (10, 10)
    assert _to_gray(np.zeros((10, 10, 4), np.uint8)).shape == (10, 10)


def test_to_gray_rejects_bad_dimensions() -> None:
    """维度非法抛错。"""
    with pytest.raises(TemplateLocatorError):
        _to_gray(np.zeros((5, 5, 5, 5), np.uint8))


def test_masked_ncc_perfect_match_is_one() -> None:
    """完全相同且掩码全开时 NCC = 1。"""
    rng = np.random.default_rng(42)
    patch = rng.integers(0, 255, (20, 20), dtype=np.uint8)
    mask = np.full((20, 20), 255, np.uint8)
    assert _masked_ncc(patch, patch, mask) == pytest.approx(1.0)


def test_masked_ncc_ignores_transparent_pixels() -> None:
    """掩码外的像素不影响结果。"""
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (20, 20), dtype=np.uint8)
    other = base.copy()
    mask = np.zeros((20, 20), np.uint8)
    mask[:, :10] = 255  # 只比较左半
    other[:, 10:] = 0   # 右半改成垃圾
    assert _masked_ncc(base, other, mask) == pytest.approx(1.0)


def test_masked_ncc_too_few_pixels_is_negative() -> None:
    """有效像素太少时返回 -2（不可信）。"""
    patch = np.zeros((20, 20), np.uint8)
    mask = np.zeros((20, 20), np.uint8)
    mask[0, 0] = 255
    assert _masked_ncc(patch, patch, mask) == -2.0


# ── TemplateLocator ─────────────────────────────────────────────


def test_locator_rejects_bad_params() -> None:
    """非法参数构造时抛错。"""
    lib = CanvasLibrary()
    with pytest.raises(TemplateLocatorError):
        TemplateLocator(lib, min_confidence=0.0)
    with pytest.raises(TemplateLocatorError):
        TemplateLocator(lib, min_confidence=1.5)
    with pytest.raises(TemplateLocatorError):
        TemplateLocator(lib, search_ratio=0.0)


def test_locator_reports_no_template_for_unknown_map() -> None:
    """未解包地图返回 (None, "no_template")。"""
    loc = TemplateLocator()
    result, method = loc.locate_with_fallback(
        np.zeros((720, 1280, 3), np.uint8), 999999999
    )
    assert result is None
    assert method == "no_template"


def test_search_slice_finds_exact_position() -> None:
    """给定正确的切片高度，_search_slice 能精确找回位置。"""
    lib = CanvasLibrary()
    loc = TemplateLocator(lib)

    canvas = lib.load(101000000)
    alpha = canvas[:, :, 3]
    rgb = canvas[:, :, :3]
    cg = _to_gray(rgb)

    slice_h = 112
    scroll_y = 120
    patch = rgb[scroll_y:scroll_y + slice_h].copy()
    patch_alpha = alpha[scroll_y:scroll_y + slice_h]

    frame = np.full((200, 260, 3), 30, np.uint8)
    px, py = 14, 38
    region = frame[py:py + slice_h, px:px + patch.shape[1]]
    a = patch_alpha[:, :, None].astype(np.float32) / 255.0
    blended = patch.astype(np.float32) * a + region.astype(np.float32) * (1 - a)
    frame[py:py + slice_h, px:px + patch.shape[1]] = blended.astype(np.uint8)

    gray = _to_gray(frame)
    found = loc._search_slice(
        gray, cg, alpha, factor=1, heights=(slice_h,)
    )
    assert found is not None
    left, top, _w, h, sy, conf = found
    assert left == px, f"left={left}，应 {px}"
    assert top == py, f"top={top}，应 {py}"
    assert h == slice_h
    assert sy == scroll_y, f"scroll_y={sy}，应 {scroll_y}"
    assert conf >= DEFAULT_MIN_CONFIDENCE


def test_estimate_window_returns_none_for_plain_image() -> None:
    """没有小地图边框的纯色画面，估不出窗口（应返回 None 而不是瞎猜）。"""
    loc = TemplateLocator()
    blank = np.full((720, 1280), 40, np.uint8)
    assert loc._estimate_window(blank) is None


def test_estimate_window_finds_minimap_on_real_fixture() -> None:
    """真实截图上能估出窗口高度（112）。"""
    fixture = Path(".tmp/locator_probe/full.png")
    if not fixture.is_file():
        pytest.skip("缺少真实截图 fixture")
    frame = cv2.imread(str(fixture))
    if frame is None:
        pytest.skip("fixture 无法解码")
    gray = _to_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    loc = TemplateLocator()
    window = loc._estimate_window(gray)
    assert window is not None, "应能估出小地图窗口"
    _x, _y, _w, h = window
    assert abs(h - 112) <= 4, f"高度={h}，应约 112"


def test_locate_result_properties() -> None:
    """LocateResult 的派生属性。"""
    r = LocateResult(
        map_id=101000000, left=14, top=38, width=179, height=112,
        confidence=0.9, scroll_x=0, scroll_y=210,
        canvas_width=179, canvas_height=322,
    )
    assert r.right == 193
    assert r.bottom == 150
    assert r.center == (14 + 89, 38 + 56)
    # 滚动比例：210 / (322-112) = 1.0（底部）
    assert r.scroll_ratio_y == pytest.approx(1.0)


def test_default_max_height_fraction_is_08() -> None:
    """切片高度上限必须是 0.8（实测 1.0 会误判）。"""
    assert DEFAULT_MAX_HEIGHT_FRACTION == 0.8

# ── 白框降级 ───────────────────────────────────────────────────


def test_fallback_returns_no_template_when_both_fail() -> None:
    """无模板且白框也失败时返回 (None, "no_template")。"""
    loc = TemplateLocator()
    blank = np.full((720, 1280, 3), 40, np.uint8)
    result, method = loc.locate_with_fallback(blank, 999999999)
    assert result is None
    assert method == "no_template"


def test_fallback_uses_white_frame_for_unpacked_map() -> None:
    """未解包地图应回退白框，并成功定位。"""
    fixture = Path(".tmp/locator_probe/full.png")
    if not fixture.is_file():
        pytest.skip("缺少真实截图 fixture")
    frame = cv2.imread(str(fixture))
    if frame is None:
        pytest.skip("fixture 无法解码")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    loc = TemplateLocator()
    result, method = loc.locate_with_fallback(rgb, 999999999)
    assert method == "white_frame", f"应回退白框，实际 {method}"
    assert result is not None
    assert result.scroll_y == 0, "白框给不出滚动偏移，必须是 0"
    assert result.canvas_width == 0
    # 位置应与模板路径接近（两条独立方法交叉验证）
    assert abs(result.left - 14) <= 6, f"left={result.left}"
    assert abs(result.top - 38) <= 6, f"top={result.top}"


def test_fallback_does_not_fall_back_on_low_confidence() -> None:
    """有模板但匹配失败时不回退——说明"当前不在地图里"，不是"没数据"。"""
    loc = TemplateLocator()
    blank = np.full((720, 1280, 3), 40, np.uint8)
    result, method = loc.locate_with_fallback(blank, 101000000)
    assert result is None
    assert method == "low_confidence"


def test_template_and_white_frame_agree_on_position() -> None:
    """两条独立路径给出的位置必须高度一致（交叉验证）。"""
    fixture = Path(".tmp/locator_probe/full.png")
    if not fixture.is_file():
        pytest.skip("缺少真实截图 fixture")
    frame = cv2.imread(str(fixture))
    if frame is None:
        pytest.skip("fixture 无法解码")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    loc = TemplateLocator()

    by_template, m1 = loc.locate_with_fallback(rgb, 101000000)
    by_white, m2 = loc.locate_with_fallback(rgb, 999999999)
    assert m1 == "template"
    assert m2 == "white_frame"
    assert by_template is not None and by_white is not None
    assert abs(by_template.left - by_white.left) <= 4, (
        f"模板 left={by_template.left}，白框 left={by_white.left}"
    )
    assert abs(by_template.top - by_white.top) <= 4, (
        f"模板 top={by_template.top}，白框 top={by_white.top}"
    )


def test_scroll_ratio_y_range() -> None:
    """scroll_ratio_y 必须落在 [0, 1]。"""
    r = LocateResult(
        map_id=1, left=0, top=0, width=179, height=112,
        confidence=0.9, scroll_x=0, scroll_y=210,
        canvas_width=179, canvas_height=322,
    )
    assert 0.0 <= r.scroll_ratio_y <= 1.0
    assert r.scroll_ratio_y == pytest.approx(1.0)
