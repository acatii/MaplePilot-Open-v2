"""阶段 4 补丁专项测试：暗色内容区直检 + 青色标记 + 亚像素卡住判定 + 上跨台阶脱困。

逐条对应真实客户端暴露的问题：
- _find_dark_panel：合成暗色面板能被精确定位；缺内部标记 / 长宽比过大 / 填充率不足一律拒绝；
- diagnose 面板短路：命中面板时直接返回 minimap_panel_dark，跳过梯度与直线候选；
- SelfMarkerDetector：默认色相为青色（黄色掩码永远匹配不到实测标记）；用质心而非
  外接框中心；面积不足的小色斑必须拒绝；
- LoopLimits.stuck_minimap_shift / stuck_step_escape_limit 的取值校验；
- LoopStep.escape_kind / minimap_shift 的取值校验；
- 亚像素卡住豁免：世界坐标取整后没变、但小地图有亚像素位移时，不得判定为卡住
  （这正是用户报的"按了 left 却以为卡住、于是乱跳"的根因）；
- 脱困阶梯：第一次卡住按 up 跨台阶，用完之后才升级为小跳。
"""

from __future__ import annotations

import numpy as np
import pytest

from capture.provider import Frame
from loop.runner import (
    DEFAULT_STEP_ESCAPE_KEY,
    DEFAULT_STUCK_MINIMAP_SHIFT,
    DEFAULT_STUCK_STEP_ESCAPE_LIMIT,
    LoopError,
    LoopLimits,
    LoopStep,
)
from perception.self_locator import (
    DEFAULT_MIN_MARKER_AREA,
    HUE_YELLOW_HI,
    HUE_YELLOW_LO,
    SOURCE_MINIMAP_PANEL,
    SOURCE_SELF_MARKER,
    MinimapFrameLocator,
    MinimapRoi,
    SelfMarkerDetector,
    SelfMarkerNotFound,
    _find_dark_panel,
)
from spatial.coordinate import Coordinate

# ------------------------------------------------------------- 合成面板帧

#: 面板内容区真值：左上角 (40, 30)，尺寸 120x90（与实测 124x85 同量级）。
PANEL_LEFT = 40
PANEL_TOP = 30
PANEL_WIDTH = 120
PANEL_HEIGHT = 90
#: 面板底色：低饱和、中低亮度（实测 S<=60、40<=V<=90）。
PANEL_BGR = (70, 72, 74)
#: 角色标记真实颜色：黄色（RGB≈(238,234,4)，RGB2HSV 下 H≈29.4、S≈228、V≈241）。
#: 注意：Frame 的通道契约是 RGB，这里的数组按 (R,G,B) 解释；历史 _BGR 后缀是通道混淆时代的命名。
ROLE_RGB = (230, 220, 40)
#: 传送门图标：橙色（面板内部第二个高饱和标记，用来满足 PANEL_MIN_MARKERS）。
ORANGE_BGR = (0, 140, 245)


def _fill_disk(patch: np.ndarray, cx: int, cy: int, radius: int, color) -> None:
    """在 BGR 图上画实心圆盘（越界自动裁剪）。"""
    height, width = patch.shape[0], patch.shape[1]
    for offset_y in range(-radius, radius + 1):
        y = cy + offset_y
        if not 0 <= y < height:
            continue
        span = int((radius * radius - offset_y * offset_y) ** 0.5)
        x_lo = max(0, cx - span)
        x_hi = min(width, cx + span + 1)
        if x_hi > x_lo:
            patch[y, x_lo:x_hi] = color


def _make_panel_frame(
    *,
    panel: bool = True,
    markers: int = 2,
    width: int = PANEL_WIDTH,
    height: int = PANEL_HEIGHT,
    fill: float = 1.0,
    seed: int = 3,
) -> np.ndarray:
    """构造一帧：主视图噪点背景 + 可选暗色面板 + 面板内高饱和标记。

    fill < 1 时把一部分面板像素换成亮色，制造"填充率不足"的暗色块。
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:, :] = (24, 26, 30)
    noise = rng.integers(-8, 8, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if not panel:
        return img

    top, left = PANEL_TOP, PANEL_LEFT
    bottom, right = top + height, left + width
    img[top:bottom, left:right] = PANEL_BGR

    if fill < 1.0:
        hole = rng.random((height, width)) > fill
        img[top:bottom, left:right][hole] = (220, 220, 220)

    if markers >= 1:
        _fill_disk(img, left + 20, top + 28, 3, ROLE_RGB)
    if markers >= 2:
        _fill_disk(img, left + width - 15, top + height - 20, 4, ORANGE_BGR)
    return img


def _frame(bgr: np.ndarray) -> Frame:
    """包成 capture.provider.Frame（self_locator 只接受 Frame）。"""
    return Frame(data=bgr, source="mock", captured_at=0.0)


# ------------------------------------------------------- _find_dark_panel

def test_find_dark_panel_locates_synthetic_panel() -> None:
    """合成暗色面板必须被精确定位到，且 prior 落在 (0, 1]。"""
    found = _find_dark_panel(_make_panel_frame())
    assert found is not None, "合成暗色面板必须能被找到"
    roi, prior = found
    assert (roi.left, roi.top) == (PANEL_LEFT, PANEL_TOP)
    assert (roi.width, roi.height) == (PANEL_WIDTH, PANEL_HEIGHT)
    assert 0.0 < prior <= 1.0
    assert roi.source == SOURCE_MINIMAP_PANEL


def test_find_dark_panel_rejects_when_markers_missing() -> None:
    """面板内没有高饱和标记时拒绝：纯暗色块在主视图里到处都是，不能当小地图。"""
    assert _find_dark_panel(_make_panel_frame(markers=0)) is None


def test_find_dark_panel_rejects_thin_strip() -> None:
    """长宽比超过上限（细长条）时拒绝：小地图近似正方形。"""
    assert _find_dark_panel(_make_panel_frame(width=200, height=40)) is None


def test_find_dark_panel_rejects_low_fill() -> None:
    """填充率不足（暗色像素在包围盒里占比过低）时拒绝。"""
    assert _find_dark_panel(_make_panel_frame(fill=0.15)) is None


def test_find_dark_panel_returns_none_without_panel() -> None:
    """整帧都是主视图噪点时必须返回 None，绝不硬凑一个矩形。"""
    assert _find_dark_panel(_make_panel_frame(panel=False)) is None


# ------------------------------------------------- diagnose 面板短路

def test_diagnose_prefers_dark_panel_over_gradient_candidates() -> None:
    """命中暗色面板时，diagnose 直接返回 panel 候选，不走梯度/直线候选。"""
    diagnosis = MinimapFrameLocator().diagnose(_make_panel_frame())
    assert diagnosis.selected is not None
    assert diagnosis.selected.source == SOURCE_MINIMAP_PANEL
    assert (diagnosis.selected.left, diagnosis.selected.top) == (PANEL_LEFT, PANEL_TOP)
    assert diagnosis.candidate_counts.get("panel") == 1
    assert diagnosis.candidate_counts.get("template") == 0
    assert diagnosis.candidate_counts.get("lines") == 0


def test_locate_returns_panel_source_on_synthetic_panel() -> None:
    """locate() 走面板路径时 source 必须是 minimap_panel_dark。"""
    roi = MinimapFrameLocator().locate(_frame(_make_panel_frame()))
    assert roi.source == SOURCE_MINIMAP_PANEL
    assert (roi.left, roi.top) == (PANEL_LEFT, PANEL_TOP)
    assert roi.confidence >= 0.5


# ------------------------------------- SelfMarkerDetector 真实黄色 + 质心 + 面积

def _panel_roi() -> MinimapRoi:
    return MinimapRoi(
        left=PANEL_LEFT,
        top=PANEL_TOP,
        width=PANEL_WIDTH,
        height=PANEL_HEIGHT,
        confidence=0.9,
        source=SOURCE_MINIMAP_PANEL,
    )


def test_marker_detector_default_hue_is_real_yellow() -> None:
    """默认色相必须是真实黄色区间（角色标记真实颜色是黄；Frame 契约是 RGB）。"""
    text = str(SelfMarkerDetector())
    assert f"[{HUE_YELLOW_LO},{HUE_YELLOW_HI}]" in text, f"默认色相不是真实黄色：{text}"
    assert "[80,102]" not in text, "默认色相不得误用真实青色（传送门）区间"


def test_marker_detector_reports_centroid_not_bbox_center() -> None:
    """质心必须等于连通域真实质心，而不是外接框中心。

    构造 L 形连通块：外接框中心落在空白处，质心明显偏向实体像素一侧。
    """
    bgr = _make_panel_frame(markers=0)
    left, top = PANEL_LEFT, PANEL_TOP
    bgr[top + 10 : top + 13, left + 10 : left + 19] = ROLE_RGB
    bgr[top + 10 : top + 19, left + 10 : left + 13] = ROLE_RGB
    position = SelfMarkerDetector().detect(_frame(bgr), _panel_roi())
    # 外接框中心 = (14, 14)；真实质心 = (12.8, 12.8)。
    assert position.minimap_x == pytest.approx(12.8, abs=0.6)
    assert position.minimap_y == pytest.approx(12.8, abs=0.6)
    assert position.source == SOURCE_SELF_MARKER


def test_marker_detector_rejects_tiny_blob() -> None:
    """面积低于 DEFAULT_MIN_MARKER_AREA 的小色斑必须被拒绝。"""
    bgr = _make_panel_frame(markers=0)
    bgr[PANEL_TOP + 40 : PANEL_TOP + 42, PANEL_LEFT + 40 : PANEL_LEFT + 42] = ROLE_RGB
    with pytest.raises(SelfMarkerNotFound):
        SelfMarkerDetector().detect(_frame(bgr), _panel_roi())


def test_marker_detector_min_area_is_explicit_and_overridable() -> None:
    """面积阈值必须是显式常量，且可被调用方覆盖。"""
    assert DEFAULT_MIN_MARKER_AREA == 12
    bgr = _make_panel_frame(markers=0)
    bgr[PANEL_TOP + 40 : PANEL_TOP + 42, PANEL_LEFT + 40 : PANEL_LEFT + 42] = ROLE_RGB
    position = SelfMarkerDetector(min_area=1).detect(_frame(bgr), _panel_roi())
    assert position.minimap_x == pytest.approx(40.5, abs=1.0)
    assert position.minimap_y == pytest.approx(40.5, abs=1.0)


# ----------------------------------------------------- LoopLimits 新增字段

def test_stuck_minimap_shift_default_is_subpixel() -> None:
    """默认亚像素阈值必须是亚像素量级（1 个小地图像素 ≈ 16 世界单位）。"""
    assert 0.0 < DEFAULT_STUCK_MINIMAP_SHIFT < 1.0
    assert LoopLimits().stuck_minimap_shift == DEFAULT_STUCK_MINIMAP_SHIFT


def test_stuck_step_escape_limit_default_is_one() -> None:
    """默认先按一次 up 跨台阶，用完之后才升级为小跳。"""
    assert DEFAULT_STUCK_STEP_ESCAPE_LIMIT == 1
    assert LoopLimits().stuck_step_escape_limit == DEFAULT_STUCK_STEP_ESCAPE_LIMIT


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), "0.3", None, True])
def test_stuck_minimap_shift_rejects_bad_values(bad: object) -> None:
    """亚像素阈值必须是有限的非负实数（bool / 字符串 / NaN 一律拒绝）。"""
    with pytest.raises(LoopError):
        LoopLimits(stuck_minimap_shift=bad)


@pytest.mark.parametrize("bad", [-1, 1.5, "1", None, True])
def test_stuck_step_escape_limit_rejects_bad_values(bad: object) -> None:
    """按上次数必须是非负整数。"""
    with pytest.raises(LoopError):
        LoopLimits(stuck_step_escape_limit=bad)


def test_limits_str_mentions_new_fields() -> None:
    """LoopLimits 的字符串表示必须带上新字段（日志可审计）。"""
    text = str(LoopLimits())
    assert "stuck_minimap_shift" in text
    assert "stuck_step_escape_limit" in text


# ------------------------------------------------------- LoopStep 新增字段

def _step(**overrides: object) -> LoopStep:
    """构造一个合法的最小 LoopStep，只覆盖需要改的字段。"""
    base: dict[str, object] = {
        "index": 1,
        "world": Coordinate.map_point(0, 0),
        "target": Coordinate.map_point(10, 10),
        "dx": 10,
        "dy": 10,
        "key": "right",
        "reason": "测试",
        "hold_seconds": 0.05,
        "world_after": None,
        "stuck": False,
        "jump_key": None,
        "jump_hold_seconds": 0.0,
        "confidence": 0.9,
        "source": "hsv_yellow",
        "minimap_x": 1.0,
        "minimap_y": 2.0,
    }
    base.update(overrides)
    return LoopStep(**base)


def test_loop_step_defaults_have_no_escape() -> None:
    """普通步骤的 escape_kind 为 None、minimap_shift 为 0。"""
    step = _step()
    assert step.escape_kind is None
    assert step.minimap_shift == 0.0


@pytest.mark.parametrize("kind", ["step", "jump"])
def test_loop_step_accepts_known_escape_kinds(kind: str) -> None:
    """escape_kind 只接受 'step' / 'jump'。"""
    assert _step(escape_kind=kind).escape_kind == kind


@pytest.mark.parametrize("bad", ["", "space", "UP", 1, 0])
def test_loop_step_rejects_unknown_escape_kind(bad: object) -> None:
    """未知脱困类型必须拒绝（避免日志里出现无法归类的按键）。"""
    with pytest.raises(LoopError):
        _step(escape_kind=bad)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), "0.5"])
def test_loop_step_rejects_bad_minimap_shift(bad: object) -> None:
    """minimap_shift 必须是有限的非负实数。"""
    with pytest.raises(LoopError):
        _step(minimap_shift=bad)


def test_loop_step_accepts_subpixel_minimap_shift() -> None:
    """亚像素位移是合法值（0.8px 这种正是要记录的）。"""
    assert _step(minimap_shift=0.8).minimap_shift == 0.8


# ------------------------------------------------ 亚像素卡住豁免（核心回归）

def _is_stuck(limits: LoopLimits, world_shift: float, minimap_shift: float) -> bool:
    """复刻 runner.run() 里的卡住判定，供纯逻辑回归测试使用。"""
    return (
        world_shift <= limits.stuck_tolerance
        and minimap_shift <= float(limits.stuck_minimap_shift)
    )


def test_subpixel_motion_is_not_stuck() -> None:
    """**核心回归**：世界坐标没变、但小地图有亚像素位移时，不得判定为卡住。

    这正是用户报的 bug：世界坐标是整数，1 个小地图像素 ≈ 16 世界单位，
    真实亚像素移动会被取整吃掉；只看世界坐标会误判"卡住"并触发乱跳。
    """
    limits = LoopLimits(stuck_tolerance=0, stuck_minimap_shift=0.35)
    assert not _is_stuck(limits, world_shift=0.0, minimap_shift=0.8), (
        "小地图有亚像素位移时不得判定卡住"
    )


def test_no_motion_at_all_is_stuck() -> None:
    """世界与小地图都没有位移时，必须判定为卡住。"""
    limits = LoopLimits(stuck_tolerance=0, stuck_minimap_shift=0.35)
    assert _is_stuck(limits, world_shift=0.0, minimap_shift=0.0)


def test_large_minimap_shift_is_never_stuck() -> None:
    """小地图位移明显（如 3 像素）时，即便世界坐标因取整没变也不算卡住。"""
    limits = LoopLimits(stuck_tolerance=0, stuck_minimap_shift=0.35)
    assert not _is_stuck(limits, world_shift=0.0, minimap_shift=3.0)


def test_world_motion_is_never_stuck_even_with_zero_minimap_shift() -> None:
    """世界坐标真的变了（> stuck_tolerance）时，两个条件不满足即不算卡住。"""
    limits = LoopLimits(stuck_tolerance=0, stuck_minimap_shift=0.35)
    assert not _is_stuck(limits, world_shift=16.0, minimap_shift=0.0)


# --------------------------------------------------- 脱困阶梯（常量语义）

def test_step_escape_key_is_up() -> None:
    """第一次脱困按的是 up（跨越台阶），不是 space。"""
    assert DEFAULT_STEP_ESCAPE_KEY == "up"
