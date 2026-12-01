"""分层定位流水线专项测试：第一层白框 + 第二层双色相质心 + 第三层坐标换算。

逐条对应真实客户端实测与用户要求：
- 第一层：白色 UI 边框能在左上象限锁定小地图 BBox；非白/无深色内容/长宽比
  过大/尺寸越界一律拒绝；本帧失败时只能用**上一帧的框**校验后回退，绝不乱找；
- 第二层：青色优先于黄色（实测橙色传送门环比角色标记面积更大，按面积排序会
  选错）；用质心而非外接框中心；面积不足的小色斑必须拒绝；
- 第三层：坐标转换必须保留；未标定时显式拒绝；flip_y=False 时 y 同向；
- 三层解耦：任一层可单独调用，第一/二层不依赖标定。
"""

from __future__ import annotations

import numpy as np
import pytest

from capture.provider import Frame
from loop.layered_locator import (
    LayeredLocatorError,
    LayeredSelfLocator,
    LayeredSelfLocatorAdapter,
)
from loop.runner import LocatorLike
from perception.self_locator import (
    DEFAULT_MIN_MARKER_AREA,
    MARKER_HUE_RANGES,
    SOURCE_MINIMAP_WHITE,
    SOURCE_SELF_MARKER_HUE,
    SOURCE_SELF_MARKER_SOLID,
    MinimapFrameNotFound,
    MinimapPipeline,
    MinimapRoi,
    SelfLocator,
    SelfMarkerNotFound,
    SelfPosition,
    WhiteFrameCandidate,
    _longest_run,
    _merge_indices,
    find_marker_centroid,
    find_white_frame,
)
from spatial.coordinate import Coordinate
from spatial.coordinate_stage import (
    CoordinateStage,
    CoordinateStageError,
    default_coordinate_stage,
)
from spatial.minimap_map import (
    AffineMinimapMapper,
    MinimapCalibration,
    NotCalibratedError,
)

# --------------------------------------------------------------- 合成帧常量

#: 白框真值：与实测同量级（实测 (12,62) 134x87）。
FRAME_W = 640
FRAME_H = 480
WIN_LEFT = 20
WIN_TOP = 24
WIN_WIDTH = 134
WIN_HEIGHT = 87
#: 白框内部深色内容区（实测相对窗口：left+5 / top+1 / 右 5 / 下 1）。
CONTENT_INSET_X = 5
CONTENT_INSET_TOP = 1
CONTENT_INSET_BOTTOM = 1

#: 纯白边框（实测 S=0、V=255）。
WHITE_BGR = (255, 255, 255)
#: 窗口外侧背景：近乎全黑（实测 V=12）。
BACKGROUND_BGR = (12, 12, 12)
#: 内容区底色：低饱和中低亮度深色地图（实测 S<=60、40<=V<=90）。
CONTENT_BGR = (70, 72, 74)
#: 角色标记**真实颜色**：黄色（RGB2HSV 下 H≈29.4、S≈238、V≈238）。
#: 注意：Frame 的通道契约是 RGB，这些元组按 (R,G,B) 解释；历史 _BGR 后缀是通道混淆时代的命名。
ROLE_RGB = (230, 220, 40)
#: 传送门**真实颜色**：青色（RGB2HSV 下 H≈97）。实测传送门是空心环、且面积比角色标记更大，
#: 用来验证"真实黄色（角色）优先"不会被面积更大的传送门抢走。
PORTAL_RGB = (0, 240, 240)
#: 区间之外的颜色（RGB2HSV 下 H≈103，刚好落在真实青色区间 [80,102] 之外）——验证不误伤。
OUT_OF_RANGE_RGB = (0, 140, 245)


def _fill_rect(
    patch: np.ndarray,
    left: int,
    top: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
) -> None:
    """在 BGR 图上填充矩形（越界自动裁剪）。"""
    height_limit, width_limit = patch.shape[0], patch.shape[1]
    x0 = max(0, left)
    y0 = max(0, top)
    x1 = min(width_limit, left + width)
    y1 = min(height_limit, top + height)
    if x0 < x1 and y0 < y1:
        patch[y0:y1, x0:x1] = color


def _fill_disk(patch: np.ndarray, cx: int, cy: int, radius: int, color) -> None:
    """在 BGR 图上画实心圆盘（越界自动裁剪）。"""
    height, width = patch.shape[0], patch.shape[1]
    for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                patch[y, x] = color


def _make_frame(
    *,
    window: tuple[int, int, int, int] | None = (WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT),
    markers: tuple[tuple[int, int, int, int, tuple[int, int, int]], ...] = (),
    frame_width: int = FRAME_W,
    frame_height: int = FRAME_H,
) -> np.ndarray:
    """造一帧：黑底 + 白色边框窗口 + 深色内容区 + 若干标记。

    markers 每项为 (局部 x, 局部 y, 半径, 颜色)，坐标相对**内容区**。
    """
    frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    if window is None:
        return frame
    left, top, width, height = window
    # 白色边框（整块白），内部再覆盖深色内容区，留下 1px 白边。
    _fill_rect(frame, left, top, width, height, WHITE_BGR)
    content_left = left + CONTENT_INSET_X
    content_top = top + CONTENT_INSET_TOP
    content_width = width - CONTENT_INSET_X - 5
    content_height = height - CONTENT_INSET_TOP - CONTENT_INSET_BOTTOM
    _fill_rect(frame, content_left, content_top, content_width, content_height, CONTENT_BGR)
    for local_x, local_y, radius, color in markers:
        _fill_disk(frame, content_left + local_x, content_top + local_y, radius, color)
    return frame


def _frame(bgr: np.ndarray) -> Frame:
    """把 BGR 数组包成 capture 的 Frame。"""
    return Frame(data=bgr, source="synthetic", captured_at=0.0)


def _content_rect(window: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """由窗口矩形推出内容区矩形。"""
    left, top, width, height = window
    return (
        left + CONTENT_INSET_X,
        top + CONTENT_INSET_TOP,
        width - CONTENT_INSET_X - 5,
        height - CONTENT_INSET_TOP - CONTENT_INSET_BOTTOM,
    )


# ------------------------------------------------------- 第一层：白框锁定


def test_longest_run_counts_consecutive_true() -> None:
    """_longest_run 数的是最长连续 True 段。"""
    assert _longest_run(np.array([], dtype=bool)) == 0
    assert _longest_run(np.array([True, True, False, True], dtype=bool)) == 2
    assert _longest_run(np.array([False, False], dtype=bool)) == 0
    assert _longest_run(np.array([True] * 7, dtype=bool)) == 7


def test_merge_indices_groups_nearby_values() -> None:
    """相邻索引（间隔 <= gap）合并成一组。"""
    assert _merge_indices([], 4) == []
    assert _merge_indices([1, 2, 3], 4) == [[1, 2, 3]]
    assert _merge_indices([1, 2, 10, 11], 4) == [[1, 2], [10, 11]]
    assert _merge_indices([0, 100], 4) == [[0], [100]]


def test_find_white_frame_locks_known_window() -> None:
    """第一层能在左上象限精确锁定白色边框窗口。"""
    bgr = _make_frame()
    candidate = find_white_frame(bgr)
    assert candidate is not None
    assert (candidate.left, candidate.top) == (WIN_LEFT, WIN_TOP)
    assert (candidate.width, candidate.height) == (WIN_WIDTH, WIN_HEIGHT)
    assert candidate.edge_fraction >= 0.9
    assert candidate.dark_fraction >= 0.35


def test_find_white_frame_rejects_frame_without_white() -> None:
    """没有白色边框时必须返回 None（绝不猜）。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    assert find_white_frame(frame) is None


def test_find_white_frame_rejects_white_box_without_dark_content() -> None:
    """纯白方块（内部没有深色内容区）不能当成小地图。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    _fill_rect(frame, WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT, WHITE_BGR)
    assert find_white_frame(frame) is None


def test_find_white_frame_ignores_white_outside_quadrant() -> None:
    """白框若不在左上象限，第一层不应命中（小地图固定在左上）。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    left = FRAME_W // 2 + 40
    top = FRAME_H // 2 + 40
    _fill_rect(frame, left, top, WIN_WIDTH, WIN_HEIGHT, WHITE_BGR)
    _fill_rect(
        frame,
        left + CONTENT_INSET_X,
        top + CONTENT_INSET_TOP,
        WIN_WIDTH - CONTENT_INSET_X - 5,
        WIN_HEIGHT - CONTENT_INSET_TOP - CONTENT_INSET_BOTTOM,
        CONTENT_BGR,
    )
    assert find_white_frame(frame) is None


def test_find_white_frame_rejects_too_small_window() -> None:
    """尺寸低于 WHITE_MIN_SIDE 的白色矩形不算小地图。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    _fill_rect(frame, 10, 10, 20, 20, WHITE_BGR)
    assert find_white_frame(frame) is None


def test_white_frame_candidate_geometry_properties() -> None:
    """候选的 right/bottom 是右/下边界（不含）。"""
    candidate = WhiteFrameCandidate(
        left=10, top=20, width=100, height=50,
        edge_fraction=1.0, dark_fraction=0.6, score=1.0,
    )
    assert candidate.right == 110
    assert candidate.bottom == 70
    assert "WhiteFrameCandidate" in str(candidate)


def test_pipeline_lock_reports_window_and_content() -> None:
    """第一层输出必须同时给出 UI 窗口与内部内容区（两者用途不同）。"""
    pipeline = MinimapPipeline()
    lock = pipeline.lock(_frame(_make_frame()))
    assert (lock.window.left, lock.window.top) == (WIN_LEFT, WIN_TOP)
    assert lock.window.source == SOURCE_MINIMAP_WHITE
    assert lock.window.confidence > 0.0
    expected = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    assert (lock.content.left, lock.content.top) == (expected[0], expected[1])
    assert (lock.content.width, lock.content.height) == (expected[2], expected[3])
    assert lock.reused_previous is False


def test_pipeline_lock_reuses_previous_when_frame_degrades() -> None:
    """本帧白框检测失败时，只能用上一帧的框重新校验后回退。"""
    pipeline = MinimapPipeline()
    good = _make_frame()
    first = pipeline.lock(_frame(good))
    assert first.reused_previous is False

    # 第二帧：上边被特效打出均匀小缺口 —— 白像素总占比仍有 0.91（过得了校验），
    # 但没有任何连续白 run 能达到长度门槛（第一层因此找不到候选）。
    degraded = good.copy()
    left, top, width, _height = WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT
    for offset in range(5, width, 11):
        degraded[top, left + offset] = CONTENT_BGR
    white_ratio = 1.0 - len(range(5, width, 11)) / width
    assert white_ratio >= 0.90, f"构造的退化帧白占比 {white_ratio:.3f} 太低"
    assert find_white_frame(degraded) is None, "构造的退化帧不应再被第一层命中"
    second = pipeline.lock(_frame(degraded))
    assert second.reused_previous is True
    assert (second.window.left, second.window.top) == (WIN_LEFT, WIN_TOP)


def test_pipeline_lock_refuses_previous_when_frame_is_garbage() -> None:
    """上一帧的框在当前帧也通不过校验时，必须报错而不是硬套旧框。"""
    pipeline = MinimapPipeline(fallback_to_structure=False)
    pipeline.lock(_frame(_make_frame()))
    garbage = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    garbage[:, :] = BACKGROUND_BGR
    with pytest.raises(MinimapFrameNotFound):
        pipeline.lock(_frame(garbage))


def test_pipeline_lock_raises_when_no_previous_and_no_white() -> None:
    """既没有白框、也没有上一帧可复用时必须如实报错。"""
    pipeline = MinimapPipeline(fallback_to_structure=False)
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = BACKGROUND_BGR
    with pytest.raises(MinimapFrameNotFound):
        pipeline.lock(_frame(frame))


def test_adapter_locate_returns_self_position_matching_pipeline() -> None:
    """适配器输出必须与第二层 MarkerFix 同构（坐标/面积/bbox/来源/置信度一致）。"""
    layered = LayeredSelfLocator()
    adapter = LayeredSelfLocatorAdapter(layered)
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))
    fix = layered.locate_marker(frame)
    position = adapter.locate(frame)
    assert isinstance(position, SelfPosition)
    assert (position.minimap_x, position.minimap_y) == (fix.px, fix.py)
    assert position.dot_area == fix.area
    assert position.dot_bbox == fix.bbox
    assert position.source == fix.source
    assert position.confidence == fix.confidence
    assert (
        position.minimap.left,
        position.minimap.top,
        position.minimap.width,
        position.minimap.height,
    ) == (fix.content.left, fix.content.top, fix.content.width, fix.content.height)


def test_adapter_and_self_locator_both_satisfy_locator_protocol() -> None:
    """接线后的统一契约：旧 SelfLocator 与适配器都必须满足 LocatorLike。"""
    assert isinstance(SelfLocator(), LocatorLike)
    assert isinstance(LayeredSelfLocatorAdapter(LayeredSelfLocator()), LocatorLike)


def test_adapter_rejects_non_layered_locator() -> None:
    with pytest.raises(LayeredLocatorError, match="LayeredSelfLocator"):
        LayeredSelfLocatorAdapter(object())  # type: ignore[arg-type]


def test_adapter_diagnose_requires_diagnostic_injection() -> None:
    """适配器只负责定位；未注入诊断器时诊断必须显式报错，不得静默。"""
    adapter = LayeredSelfLocatorAdapter(LayeredSelfLocator())
    with pytest.raises(LayeredLocatorError, match="diagnostic_locator"):
        adapter.diagnose_minimap(_frame(_make_frame()))



def test_pipeline_reset_clears_previous_lock() -> None:
    """reset 之后不再有可复用的上一帧。"""
    pipeline = MinimapPipeline()
    pipeline.lock(_frame(_make_frame()))
    assert pipeline.last_lock is not None
    pipeline.reset()
    assert pipeline.last_lock is None


def test_pipeline_content_rect_scales_with_window() -> None:
    """缩放帧：260x168 外框必须按比例切出 240x164 内容区（长宽比≈1.459）。

    回归背景：旧实现用暗色连通域，放大后只切出 250x95（长宽比 2.63），
    纵向丢约 40%。比例切割与缩放无关。
    """
    frame = _make_frame(window=(20, 24, 260, 168), frame_width=FRAME_W, frame_height=FRAME_H)
    lock = MinimapPipeline().lock(_frame(frame))
    assert (lock.window.width, lock.window.height) == (260, 168)
    content = (lock.content.left, lock.content.top, lock.content.width, lock.content.height)
    assert content == (30, 26, 240, 164)
    aspect = lock.content.width / lock.content.height
    assert abs(aspect - 1.459) <= 1.459 * 0.05, f"内容区长宽比应≈1.459，实际 {aspect:.4f}"


def test_pipeline_content_rect_unchanged_for_canonical_window() -> None:
    """canonical 134x87 外框：内容区必须仍是 (17,63) 124x85（零行为变化）。"""
    lock = MinimapPipeline().lock(_frame(_make_frame()))
    assert (lock.window.width, lock.window.height) == (134, 87)
    # 合成帧窗口在 (WIN_LEFT=20, WIN_TOP=24)，canonical 比例 => (20+5, 24+1) 124x85。
    content = (lock.content.left, lock.content.top, lock.content.width, lock.content.height)
    assert content == (25, 25, 124, 85)


def test_pipeline_default_fallback_is_disabled_and_raises() -> None:
    """默认关闭梯度兜底：无白框的彩色登录界面必须抛异常，不得返回假框。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = (30, 200, 240)  # 高饱和彩色（登录界面风格），没有白框
    assert find_white_frame(frame) is None
    with pytest.raises(MinimapFrameNotFound):
        MinimapPipeline().lock(_frame(frame))


def test_structure_fallback_plausibility_gate() -> None:
    """兜底合理性校验：像地图内容才接受，彩色登录画面必须拒绝。"""
    pipeline = MinimapPipeline()
    # 真实内容区：深色为主 + 少量亮地形（深色占比约 0.9）、饱和像素占比很低 -> 合理
    content_frame = _make_frame()
    _fill_rect(content_frame, 30, 30, 40, 20, (200, 200, 200))
    content_roi = MinimapRoi(left=25, top=25, width=124, height=85, confidence=0.5,
                             source=SOURCE_MINIMAP_WHITE)
    assert pipeline._structure_fallback_plausible(content_frame, content_roi) is True
    # 登录界面风格：高饱和像素占比 100% -> 拒绝
    colorful = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    colorful[:, :] = (30, 200, 240)
    assert pipeline._structure_fallback_plausible(colorful, content_roi) is False


def test_fallback_enabled_still_rejects_colorful_fake(monkeypatch) -> None:
    """即使显式开启 fallback，合理性校验也必须挡住彩色登录画面。"""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = (30, 200, 240)
    fake = MinimapRoi(left=100, top=100, width=300, height=300, confidence=0.5,
                      source="minimap_frame_gradient")
    pipeline = MinimapPipeline(fallback_to_structure=True)
    monkeypatch.setattr(pipeline._structure_locator, "locate", lambda _frame: fake)
    with pytest.raises(MinimapFrameNotFound):
        pipeline.lock(_frame(frame))


# ------------------------------------------------- 第二层：双色相质心定位


def test_marker_hue_ranges_cover_real_yellow_and_cyan() -> None:
    """色相表必须同时覆盖真实黄色（角色）与真实青色（传送门），且黄色排第一。"""
    ranges = MARKER_HUE_RANGES
    assert len(ranges) >= 2
    yellow_ok = any(lo <= 30 <= hi for lo, hi, _s, _v, _w in ranges)
    cyan_ok = any(lo <= 90 <= hi for lo, hi, _s, _v, _w in ranges)
    assert yellow_ok, "色相表必须覆盖真实黄色 H≈30（角色标记真实颜色）"
    assert cyan_ok, "色相表必须覆盖真实青色 H≈90（传送门真实颜色）"
    lo0, hi0, _s0, _v0, _w0 = ranges[0]
    assert lo0 <= 30 <= hi0, "真实黄色（角色）必须是第一优先级区间"


def test_find_marker_centroid_returns_centroid() -> None:
    """第二层用质心定位：圆心放在非对称位置，质心应贴着圆心。"""
    bgr = _make_frame(markers=((30, 20, 4, ROLE_RGB),))
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    found = find_marker_centroid(patch)
    assert found is not None
    px, py, area, bbox = found
    assert abs(px - 30) <= 1.0
    assert abs(py - 20) <= 1.0
    assert area >= DEFAULT_MIN_MARKER_AREA
    assert bbox[2] > 0 and bbox[3] > 0


def test_find_marker_centroid_prefers_real_yellow_role_over_larger_portal() -> None:
    """真实黄色（角色）必须优先于真实青色（传送门），即使后者面积更大。"""
    bgr = _make_frame(
        markers=(
            (30, 20, 3, ROLE_RGB),     # 角色标记（真实黄色）：面积较小
            (80, 60, 6, PORTAL_RGB),   # 传送门（真实青色）：面积明显更大
        )
    )
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    found = find_marker_centroid(patch)
    assert found is not None
    px, py, _area, _bbox = found
    assert abs(px - 30) <= 2.0, f"应选中真实黄色角色标记 (30,20)，实际 ({px},{py})"
    assert abs(py - 20) <= 2.0


def test_find_marker_centroid_falls_back_to_real_cyan_portal() -> None:
    """真实黄色完全缺席时才退回真实青色（兼容其他客户端/皮肤）。"""
    bgr = _make_frame(markers=((40, 30, 4, PORTAL_RGB),))
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    found = find_marker_centroid(patch)
    assert found is not None
    px, py, _area, _bbox = found
    assert abs(px - 40) <= 2.0
    assert abs(py - 30) <= 2.0


def test_find_marker_centroid_ignores_out_of_range_color() -> None:
    """色相在两个区间之外的颜色不能被当成标记（避免误检）。"""
    bgr = _make_frame(markers=((40, 30, 5, OUT_OF_RANGE_RGB),))
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    assert find_marker_centroid(patch) is None


def test_find_marker_centroid_rejects_tiny_speck() -> None:
    """面积不足的小色斑不能当成角色标记。"""
    bgr = _make_frame(markers=((40, 30, 1, ROLE_RGB),))
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    assert find_marker_centroid(patch, min_area=DEFAULT_MIN_MARKER_AREA) is None


def test_find_marker_centroid_returns_none_on_plain_content() -> None:
    """内容区里没有任何标记色时必须返回 None。"""
    bgr = _make_frame()
    content = _content_rect((WIN_LEFT, WIN_TOP, WIN_WIDTH, WIN_HEIGHT))
    patch = bgr[content[1] : content[1] + content[3], content[0] : content[0] + content[2]]
    assert find_marker_centroid(patch) is None


def test_pipeline_find_marker_raises_when_absent() -> None:
    """第二层找不到标记时抛 SelfMarkerNotFound（绝不返回猜的坐标）。"""
    pipeline = MinimapPipeline()
    frame = _frame(_make_frame())
    lock = pipeline.lock(frame)
    with pytest.raises(SelfMarkerNotFound):
        pipeline.find_marker(frame, lock)


def test_pipeline_locate_returns_marker_fix() -> None:
    """第一层 + 第二层串起来能给出内容区内质心坐标。"""
    pipeline = MinimapPipeline()
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))
    fix = pipeline.locate(frame)
    assert fix.source in (SOURCE_SELF_MARKER_SOLID, SOURCE_SELF_MARKER_HUE)
    assert fix.confidence > 0.0
    assert abs(fix.px - 30) <= 1.5
    assert abs(fix.py - 20) <= 1.5
    assert fix.content.width > 0


# ------------------------------------------------- 第三层：坐标换算（必须保留）


def _calibration() -> MinimapCalibration:
    """实测标定值（flip_y=False）。"""
    return MinimapCalibration(
        origin_x=-1002.09,
        origin_y=-1086.20,
        scale_x=16.0887,
        scale_y=15.8969,
        flip_y=False,
    )


def test_coordinate_stage_uncalibrated_rejects() -> None:
    """未标定时第三层必须显式拒绝换算。"""
    stage = default_coordinate_stage()
    assert stage.calibrated is False
    pipeline = MinimapPipeline()
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))
    fix = pipeline.locate(frame)
    with pytest.raises(NotCalibratedError):
        stage.to_world(fix)


def test_coordinate_stage_converts_with_flip_y_false() -> None:
    """flip_y=False：world = origin + pixel * scale，y 同向。"""
    stage = CoordinateStage(AffineMinimapMapper(_calibration()))
    assert stage.calibrated is True
    pipeline = MinimapPipeline()
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))
    fix = pipeline.locate(frame)
    world = stage.to_world(fix)
    assert isinstance(world, Coordinate)
    assert world.system == "map"
    expected_x = round(-1002.09 + fix.px * 16.0887)
    expected_y = round(-1086.20 + fix.py * 15.8969)
    assert world.x == expected_x
    assert world.y == expected_y


def test_coordinate_stage_rejects_non_marker_fix() -> None:
    """第三层只接受带 px/py 的第二层输出。"""
    stage = default_coordinate_stage()
    with pytest.raises(CoordinateStageError):
        stage.to_world(object())


def test_coordinate_stage_rejects_none_marker() -> None:
    """传 None 必须显式报错。"""
    with pytest.raises(CoordinateStageError):
        default_coordinate_stage().to_world(None)


def test_coordinate_stage_rejects_bad_mapper() -> None:
    """第三层只接受 MinimapToWorldMapper。"""
    with pytest.raises(CoordinateStageError):
        CoordinateStage(object())  # type: ignore[arg-type]


# --------------------------------------------------- 分层编排：三层可独立调用


def test_layered_locator_layers_are_independent() -> None:
    """第一层与第二层可独立调用，且不需要标定（用户当前阶段要求）。"""
    locator = LayeredSelfLocator()
    assert locator.calibrated is False
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))

    lock = locator.lock_minimap(frame)
    assert (lock.window.left, lock.window.top) == (WIN_LEFT, WIN_TOP)

    fix = locator.locate_marker(frame)
    assert abs(fix.px - 30) <= 1.5
    assert abs(fix.py - 20) <= 1.5

    with pytest.raises(NotCalibratedError):
        locator.locate(frame)


def test_layered_locator_full_three_layers() -> None:
    """注入标定后三层全部贯通。"""
    locator = LayeredSelfLocator(mapper=AffineMinimapMapper(_calibration()))
    assert locator.calibrated is True
    frame = _frame(_make_frame(markers=((30, 20, 4, ROLE_RGB),)))
    world = locator.locate(frame)
    assert world.system == "map"
    fix = locator.locate_marker(frame)
    assert world.x == round(-1002.09 + fix.px * 16.0887)


def test_layered_locator_reset_tracking() -> None:
    """reset_tracking 清空上一帧锁定。"""
    locator = LayeredSelfLocator()
    locator.lock_minimap(_frame(_make_frame()))
    assert locator.last_lock is not None
    locator.reset_tracking()
    assert locator.last_lock is None


def test_layered_locator_rejects_bad_mapper() -> None:
    """注入非 mapper 必须报错。"""
    with pytest.raises(LayeredLocatorError):
        LayeredSelfLocator(mapper=object())  # type: ignore[arg-type]


def test_pipeline_str_is_informative() -> None:
    """__str__ 要能看出关键参数（便于日志排查）。"""
    text = str(MinimapPipeline())
    assert "MinimapPipeline" in text
    assert "min_confidence" in text
    assert "LayeredSelfLocator" in str(LayeredSelfLocator())
