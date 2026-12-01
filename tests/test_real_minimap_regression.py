"""真实截图回归测试：用 2026-11-28 真机截图锁住自动识别。

为什么用真实截图做测试
======================

2026-11-28 真机：MinimapFrameNotFound，白框检测"完全失效"。
查下来发现**白框明明找到了**（edge_fraction=0.973），
失败的是"框内必须够暗"这个条件（dark=0.288 < 阈值 0.35）。

根因是新版小地图框内是「标题栏 + 信息面板 + 画布」三段结构，
整框深色占比天然达不到旧阈值。

这类问题**合成图测不出来**——必须用真实截图。
所以把真机截图存进 tests/fixtures 作为回归基准。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capture.provider import Frame
from perception.self_locator import (
    WHITE_MIN_DARK_FRACTION,
    MinimapPipeline,
    _find_dark_canvas_band,
    find_white_frame,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "minimap_20261128.png"


def _load() -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    assert FIXTURE.is_file(), f"缺少回归截图：{FIXTURE}"
    img = cv2.imread(str(FIXTURE))
    assert img is not None, f"无法读取截图：{FIXTURE}"
    return img


def test_real_screenshot_detects_minimap() -> None:
    """**核心回归**：真机截图必须能自动锁定小地图。"""
    candidate = find_white_frame(_load())
    assert candidate is not None, "真机截图检测失败——自动识别回归了"


def test_real_screenshot_box_is_accurate() -> None:
    """检测出的框必须落在实测位置附近（(9,9) 220x134）。

    注意 top 从 35 变成 9：这是**截图修复的结果**，不是回归。
    旧实现用 GetWindowDC 截整窗，顶部混进 26px 标题栏，画面整体下移；
    改用 GetDC 截纯客户区后，小地图自然上移到 y=9。
    """
    c = find_white_frame(_load())
    assert c is not None
    assert abs(c.left - 9) <= 3, f"left={c.left}，期望约 9"
    assert abs(c.top - 9) <= 3, f"top={c.top}，期望约 9（客户区截图后）"
    assert abs(c.width - 220) <= 6, f"width={c.width}，期望约 220"
    assert abs(c.height - 134) <= 8, f"height={c.height}，期望约 134"


def test_real_screenshot_dark_fraction_would_fail_old_rule() -> None:
    """**记录根因**：这张图的整框深色占比低于旧阈值。

    如果哪天有人把判据改回"整框必须够暗"，这个测试会提醒他：
    真机截图天生就达不到那个阈值。
    """
    c = find_white_frame(_load())
    assert c is not None
    assert c.dark_fraction < WHITE_MIN_DARK_FRACTION, (
        f"dark_fraction={c.dark_fraction:.3f} 竟高于旧阈值，夹具或阈值变了"
    )


def test_real_screenshot_canvas_band_matches_map_area() -> None:
    """画布带必须覆盖真实地图区域（实测 y=106..150）。"""
    c = find_white_frame(_load())
    assert c is not None
    assert c.canvas_top is not None and c.canvas_bottom is not None
    # 同样比旧值小 26px：客户区截图修复后整体上移。
    assert abs(c.canvas_top - 80) <= 3, f"canvas_top={c.canvas_top}，期望约 80"
    assert abs(c.canvas_bottom - 124) <= 5, (
        f"canvas_bottom={c.canvas_bottom}，期望约 124"
    )


def test_real_screenshot_content_roi_covers_full_width() -> None:
    """**回归**：内容区宽度必须接近框宽，不能被固定比例切掉一半。

    旧实现用固定比例切内容区，实测切出 114px（真实画布 218px），
    宽度错一半会让黄点被排除或把建筑误判成标记。
    """
    pytest.importorskip("cv2")
    img = _load()
    pipeline = MinimapPipeline()
    lock = pipeline.lock(Frame(data=img, source="t", captured_at=0.0))
    assert lock.content.width >= lock.window.width * 0.9, (
        f"内容区宽 {lock.content.width} 远小于框宽 {lock.window.width}"
    )


def test_real_screenshot_finds_marker() -> None:
    """真机截图必须能找到角色标记，且位置合理。"""
    img = _load()
    pipeline = MinimapPipeline()
    frame = Frame(data=img, source="t", captured_at=0.0)
    lock = pipeline.lock(frame)
    marker = pipeline.find_marker(frame, lock)
    assert marker.confidence > 0.5, f"标记置信度过低：{marker.confidence}"
    assert 0 <= marker.px <= lock.content.width
    assert 0 <= marker.py <= lock.content.height


def test_blank_frame_still_rejected() -> None:
    """**防误检**：纯白画面不能被当成小地图（画布带判据要真的起作用）。"""
    white = np.full((600, 800, 3), 255, dtype=np.uint8)
    assert find_white_frame(white) is None, "纯白画面被误判成小地图"


def test_dark_band_allows_small_gaps() -> None:
    """画布带要容忍内部亮区（地图里的建筑/路面会切断深色）。"""
    gray = np.full((100, 50), 200, dtype=np.uint8)
    gray[20:40, :] = 50
    gray[40:43, :] = 200
    gray[43:70, :] = 50
    band = _find_dark_canvas_band(gray)
    assert band is not None
    assert band[0] == 20
    assert band[1] >= 65, f"断裂后应合并成一条带，实际 {band}"


def test_dark_band_rejects_uniform_light() -> None:
    """纯浅色区域没有画布带。"""
    gray = np.full((100, 50), 200, dtype=np.uint8)
    assert _find_dark_canvas_band(gray) is None
