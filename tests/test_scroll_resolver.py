"""`ScrollOffsetResolver` 单测（卷轴逆解骨架）。"""
from __future__ import annotations

import numpy as np
import pytest

from spatial.scroll_resolver import (
    DEFAULT_DEAD_ZONE_RATIO,
    SCROLL_TOLERANCE_PX,
    CanvasGeometry,
    ScrollOffset,
    ScrollOffsetResolver,
    ScrollResolverError,
)


def _abandon() -> CanvasGeometry:
    """废弃都市 120000200：画布 384x50，窗口 110x50（横向卷轴）。"""
    return CanvasGeometry(canvas_w=384, canvas_h=50, visible_w=110, visible_h=50)


def _forest() -> CanvasGeometry:
    """魔法密林 101020000：画布 138x422，窗口 138x94（纵向卷轴）。"""
    return CanvasGeometry(canvas_w=138, canvas_h=422, visible_w=138, visible_h=94)


# ---------- 几何判定 ----------


def test_abandon_scrolls_horizontally_only() -> None:
    """废弃都市只横向卷轴。"""
    g = _abandon()
    assert g.scrolls_horizontally is True
    assert g.scrolls_vertically is False


def test_forest_scrolls_vertically_only() -> None:
    """魔法密林只纵向卷轴。"""
    g = _forest()
    assert g.scrolls_horizontally is False
    assert g.scrolls_vertically is True


def test_no_scroll_when_sizes_match() -> None:
    """画布与窗口同尺寸时不卷轴。"""
    g = CanvasGeometry(canvas_w=200, canvas_h=100, visible_w=200, visible_h=100)
    assert g.scrolls_horizontally is False
    assert g.scrolls_vertically is False


def test_small_difference_below_tolerance_is_not_scroll() -> None:
    """差值小于容差不算卷轴。"""
    g = CanvasGeometry(
        canvas_w=200 + SCROLL_TOLERANCE_PX,
        canvas_h=100,
        visible_w=200,
        visible_h=100,
    )
    assert g.scrolls_horizontally is False


def test_max_offset() -> None:
    """最大偏移 = 画布 - 窗口。"""
    g = _abandon()
    assert g.max_offset_x == pytest.approx(384 - 110)
    assert g.max_offset_y == pytest.approx(0.0)


# ---------- 几何兜底 ----------


def test_geometry_offset_zero_at_left_edge() -> None:
    """黄点在最左 -> 偏移 0。"""
    r = ScrollOffsetResolver()
    o = r.resolve_by_geometry(_abandon(), local_x=0.0, local_y=0.0)
    assert o.offset_x == pytest.approx(0.0)
    assert o.method == "geometry"


def test_geometry_offset_max_at_right_edge() -> None:
    """黄点在最右 -> 偏移最大。"""
    r = ScrollOffsetResolver()
    g = _abandon()
    o = r.resolve_by_geometry(g, local_x=float(g.visible_w), local_y=0.0)
    assert o.offset_x == pytest.approx(g.max_offset_x)


def test_geometry_offset_is_monotonic() -> None:
    """偏移随黄点位置单调不减。"""
    r = ScrollOffsetResolver()
    g = _abandon()
    values = [
        r.resolve_by_geometry(g, local_x=float(x), local_y=0.0).offset_x
        for x in range(0, g.visible_w + 1, 5)
    ]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:], strict=False))


def test_geometry_confidence_is_low() -> None:
    """几何兜底本质是猜测，置信度必须低于 0.5。"""
    r = ScrollOffsetResolver()
    o = r.resolve_by_geometry(_abandon(), local_x=55.0, local_y=0.0)
    assert o.confidence < 0.5


def test_geometry_vertical_scroll() -> None:
    """纵向卷轴同样生效。"""
    r = ScrollOffsetResolver()
    g = _forest()
    top = r.resolve_by_geometry(g, local_x=0.0, local_y=0.0)
    bottom = r.resolve_by_geometry(g, local_x=0.0, local_y=float(g.visible_h))
    assert top.offset_y == pytest.approx(0.0)
    assert bottom.offset_y == pytest.approx(g.max_offset_y)


def test_geometry_no_scroll_returns_zero() -> None:
    """不卷轴时偏移为 0。"""
    r = ScrollOffsetResolver()
    g = CanvasGeometry(canvas_w=200, canvas_h=100, visible_w=200, visible_h=100)
    o = r.resolve_by_geometry(g, local_x=50.0, local_y=50.0)
    assert o.offset_x == pytest.approx(0.0)
    assert o.offset_y == pytest.approx(0.0)


# ---------- 统一入口 ----------


def test_resolve_returns_none_method_when_not_scrolled() -> None:
    """不卷轴时 method 为 none，置信度 1.0。"""
    r = ScrollOffsetResolver()
    g = CanvasGeometry(canvas_w=200, canvas_h=100, visible_w=200, visible_h=100)
    o = r.resolve(g, local_x=0.0, local_y=0.0)
    assert o.method == "none"
    assert o.confidence == pytest.approx(1.0)


def test_resolve_falls_back_to_geometry_without_canvas() -> None:
    """没有画布数据时走几何兜底。"""
    r = ScrollOffsetResolver()
    o = r.resolve(_abandon(), local_x=55.0, local_y=0.0)
    assert o.method == "geometry"


def test_resolve_raises_when_template_needed_but_not_implemented() -> None:
    """提供画布时走模板匹配，当前未实现必须显式报错（不静默降级）。"""
    r = ScrollOffsetResolver()
    canvas = np.zeros((50, 384), dtype=np.uint8)
    visible = np.zeros((50, 110), dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="画布"):
        r.resolve(_abandon(), local_x=0.0, local_y=0.0,
                  canvas_gray=canvas, visible_gray=visible)


# ---------- 参数校验 ----------


@pytest.mark.parametrize("bad", [0, -1])
def test_geometry_rejects_non_positive(bad: int) -> None:
    """尺寸必须为正。"""
    with pytest.raises(ScrollResolverError):
        CanvasGeometry(canvas_w=bad, canvas_h=100, visible_w=100, visible_h=100)


def test_geometry_rejects_non_int() -> None:
    """尺寸必须是整数。"""
    with pytest.raises(ScrollResolverError):
        CanvasGeometry(canvas_w=100.0, canvas_h=100, visible_w=100, visible_h=100)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-0.1, 0.5, 0.6])
def test_dead_zone_ratio_out_of_range(bad: float) -> None:
    """死区比例必须在 [0, 0.5)。"""
    with pytest.raises(ScrollResolverError):
        ScrollOffsetResolver(dead_zone_ratio=bad)


def test_default_dead_zone_ratio() -> None:
    """默认死区 10%。"""
    assert DEFAULT_DEAD_ZONE_RATIO == pytest.approx(0.10)


# ---------- ScrollOffset ----------


def test_scroll_offset_is_scrolled() -> None:
    """偏移非零时 is_scrolled 为真。"""
    assert ScrollOffset(offset_x=10.0, offset_y=0.0).is_scrolled is True
    assert ScrollOffset(offset_x=0.0, offset_y=0.0).is_scrolled is False
