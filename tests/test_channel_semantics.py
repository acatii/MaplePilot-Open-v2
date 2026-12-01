"""通道语义回归测试：RGB 契约 + 真实黄色=角色 / 真实青色=传送门。

背景：Frame 的通道契约是 **RGB**（capture/provider.py:20,74；
capture/windows.py:383-385 把 GDI 的 BGRA 转成 RGB）。历史上 perception 误用
COLOR_BGR2HSV 解释 RGB 帧，色相呈 (120-H) mod 180 镜像，于是
"真实黄色实心块（角色）"被叫成青色、"真实青色空心环（传送门）"被叫成黄色。
本文件锁死修复后的语义，防止回归。

注意：本任务**不引入实心度过滤**（那是下一步），所以颜色优先级仍只看色相。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from perception.self_locator import (
    HUE_CYAN_HI,
    HUE_CYAN_LO,
    HUE_YELLOW_HI,
    HUE_YELLOW_LO,
    MARKER_HUE_RANGES,
    SAT_CYAN_LO,
    SAT_YELLOW_LO,
    SOURCE_SELF_MARKER,
    SOURCE_SELF_MARKER_HUE,
    SOURCE_SELF_MARKER_SOLID,
    VALUE_CYAN_LO,
    VALUE_YELLOW_LO,
    SelfMarkerDetector,
    _component_solidity,
    _find_marker_candidate,
    _rgb_to_hsv,
    find_marker_centroid,
)

#: 真实角色标记颜色（黄）：实测真实客户端 RGB≈(238,234,4)。
ROLE_YELLOW = (238, 234, 4)
#: 真实传送门颜色（青）：实测真实客户端 RGB≈(54,180,221)。
PORTAL_CYAN = (54, 180, 221)


# --------------------------------------------------------------- 通道转换本身


@pytest.mark.parametrize(
    ("rgb", "expected_h"),
    [
        ((255, 0, 0), 0),      # 红
        ((255, 255, 0), 30),   # 黄
        ((0, 255, 0), 60),     # 绿
        ((0, 255, 255), 90),   # 青
        ((0, 0, 255), 120),    # 蓝
        ((255, 0, 255), 150),  # 品红
    ],
)
def test_rgb_to_hsv_known_colors(rgb: tuple[int, int, int], expected_h: int) -> None:
    """通道转换函数对固定 RGB 色值必须产出预期 H（防再次接反）。"""
    patch = np.zeros((4, 4, 3), dtype=np.uint8)
    patch[:, :] = rgb
    h = int(_rgb_to_hsv(patch)[0, 0, 0])
    assert h == expected_h, f"RGB{rgb} 的 H 应为 {expected_h}，实际 {h}"


def test_bgr2hsv_would_mirror_yellow_into_cyan_slot() -> None:
    """反证：若继续误用 BGR2HSV，真实黄色会被算进旧 cyan 区间（H 镜像）。"""
    patch = np.zeros((4, 4, 3), dtype=np.uint8)
    patch[:, :] = (255, 255, 0)  # 真实黄色
    h_rgb = int(_rgb_to_hsv(patch)[0, 0, 0])
    h_bgr = int(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[0, 0, 0])
    assert h_rgb == 30, f"真实黄色 H 应为 30，实际 {h_rgb}"
    assert h_bgr == 90, f"误用 BGR2HSV 会把真实黄色算成 90（青色槽），实际 {h_bgr}"
    assert (120 - h_rgb) % 180 == h_bgr, "镜像关系应为 H_bgr = (120 - H_rgb) mod 180"


def test_marker_hue_ranges_real_color_semantics() -> None:
    """MARKER_HUE_RANGES 必须是真实颜色语义：黄色（角色）第一、青色（传送门）第二。"""
    assert len(MARKER_HUE_RANGES) >= 2
    (lo0, hi0, s0, v0, w0) = MARKER_HUE_RANGES[0]
    (lo1, hi1, s1, v1, w1) = MARKER_HUE_RANGES[1]
    assert (lo0, hi0, s0, v0) == (HUE_YELLOW_LO, HUE_YELLOW_HI, SAT_YELLOW_LO, VALUE_YELLOW_LO)
    assert (lo1, hi1, s1, v1) == (HUE_CYAN_LO, HUE_CYAN_HI, SAT_CYAN_LO, VALUE_CYAN_LO)
    assert lo0 <= 30 <= hi0, "第一优先级必须覆盖真实黄色 H≈30（角色）"
    assert not (lo0 <= 90 <= hi0), "第一优先级不得覆盖真实青色 H≈90（传送门）"
    assert lo1 <= 90 <= hi1, "第二优先级必须覆盖真实青色 H≈90（传送门）"
    assert w0 > w1, "角色（黄色）权重应高于传送门（青色）"


# --------------------------------------------------------------- 合成帧语义


def _patch() -> np.ndarray:
    """85x124 深色地图内容区（RGB）。"""
    img = np.zeros((85, 124, 3), dtype=np.uint8)
    img[:, :] = (74, 62, 62)
    return img


def _disk(img: np.ndarray, cx: int, cy: int, r: int, color) -> None:
    cv2.circle(img, (cx, cy), r, color, -1)


def _ring(img: np.ndarray, cx: int, cy: int, r: int, thickness: int, color) -> None:
    cv2.circle(img, (cx, cy), r, color, thickness)


def test_real_yellow_solid_role_is_selected() -> None:
    """真实黄色实心块（角色）被选中，即使真实青色空心环面积更大。"""
    img = _patch()
    _disk(img, 30, 20, 3, ROLE_YELLOW)              # 角色：小面积实心
    _ring(img, 80, 60, 6, 2, PORTAL_CYAN)           # 传送门：面积更大的空心环
    found = find_marker_centroid(img)
    assert found is not None
    px, py, area, bbox = found
    assert abs(px - 30) <= 1.5 and abs(py - 20) <= 1.5, (
        f"应选中真实黄色角色块 (30,20)，实际 ({px},{py})"
    )
    assert area >= 12


def test_real_cyan_hollow_portal_not_selected_when_yellow_present() -> None:
    """有真实黄色实心块时，真实青色空心环不得被选中。"""
    img = _patch()
    _disk(img, 30, 20, 3, ROLE_YELLOW)
    _ring(img, 80, 60, 8, 3, PORTAL_CYAN)
    found = find_marker_centroid(img)
    assert found is not None
    px, py, _area, _bbox = found
    assert not (abs(px - 80) <= 2.0 and abs(py - 60) <= 2.0), (
        f"不应选中传送门 (80,60)，实际 ({px},{py})"
    )


def test_real_cyan_solid_selected_when_no_yellow() -> None:
    """真实黄色缺席时，真实青色的**实心**块仍可被选中（颜色兜底）。

    注意：兜底只在"实心候选"之间发生；真实青色的空心环会被实心度剔除（见 S4），
    所以这里必须用实心块而不是环。
    """
    img = _patch()
    _disk(img, 80, 60, 4, PORTAL_CYAN)
    found = find_marker_centroid(img)
    assert found is not None
    px, py, _area, _bbox = found
    assert abs(px - 80) <= 1.5 and abs(py - 60) <= 1.5, (
        f"兜底应选中真实青色实心块 (80,60)，实际 ({px},{py})"
    )


def test_new_masks_match_legacy_bgr_masks_for_real_marker_colors() -> None:
    """等价性回归：真实标记色上，新掩码与旧 BGR 掩码逐像素一致。

    旧语义：COLOR_BGR2HSV + [84,112]/[18,40]；新语义：COLOR_RGB2HSV + 真实颜色区间。
    对这两个远离区间端点的真实标记色，掩码必须完全相同（修复前行为 = 修复后行为）。
    """
    img = _patch()
    _disk(img, 30, 20, 3, ROLE_YELLOW)
    _ring(img, 80, 60, 6, 2, PORTAL_CYAN)
    hsv_old = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_new = _rgb_to_hsv(img)
    old_role = cv2.inRange(
        hsv_old, np.array([84, 150, 180], np.uint8), np.array([112, 255, 255], np.uint8)
    )
    new_role = cv2.inRange(
        hsv_new,
        np.array([HUE_YELLOW_LO, SAT_YELLOW_LO, VALUE_YELLOW_LO], np.uint8),
        np.array([HUE_YELLOW_HI, 255, 255], np.uint8),
    )
    old_portal = cv2.inRange(
        hsv_old, np.array([18, 80, 120], np.uint8), np.array([40, 255, 255], np.uint8)
    )
    new_portal = cv2.inRange(hsv_new, np.array([HUE_CYAN_LO, SAT_CYAN_LO, VALUE_CYAN_LO], np.uint8),
                             np.array([HUE_CYAN_HI, 255, 255], np.uint8))
    assert np.array_equal(old_role, new_role), "角色掩码（旧 BGR vs 新 RGB）不一致"
    assert np.array_equal(old_portal, new_portal), "传送门掩码（旧 BGR vs 新 RGB）不一致"


def test_solidity_primary_hue_secondary() -> None:
    """S2 颜色对调：青色实心块 + 更大的黄色空心环 → 必须选青色实心块。

    这是本轮的核心回归锚点：实心度是主判据，颜色对调也不会选错；
    上一轮（只有色相优先级时）该场景会错误地选中黄色空心环。
    """
    img = _patch()
    _disk(img, 30, 20, 3, PORTAL_CYAN)      # 实心块（真实青色）
    _ring(img, 80, 60, 8, 3, ROLE_YELLOW)   # 空心环（真实黄色，面积更大、色相优先级更高）
    candidate = _find_marker_candidate(img)
    assert candidate is not None
    assert abs(candidate.px - 30) <= 1.5 and abs(candidate.py - 20) <= 1.5, (
        f"实心度主判据应选中青色实心块 (30,20)，实际 ({candidate.px},{candidate.py})"
    )
    assert candidate.source == SOURCE_SELF_MARKER_SOLID, (
        f"只有青色通道留下实心候选，来源应为 marker_solid，实际 {candidate.source}"
    )


def test_hue_breaks_solidity_tie_s3() -> None:
    """S3 两个都是实心块 → 实心度打平，由色相优先级选真实黄色（角色）。"""
    img = _patch()
    _disk(img, 30, 20, 3, ROLE_YELLOW)
    _disk(img, 80, 60, 4, PORTAL_CYAN)
    candidate = _find_marker_candidate(img)
    assert candidate is not None
    assert abs(candidate.px - 30) <= 1.5 and abs(candidate.py - 20) <= 1.5, (
        f"实心度打平后应由黄色优先，实际 ({candidate.px},{candidate.py})"
    )
    assert candidate.source == SOURCE_SELF_MARKER_HUE, (
        f"两个色相通道都有实心候选，来源应为 marker_solid_hue，实际 {candidate.source}"
    )


def test_all_hollow_returns_none_s4() -> None:
    """S4 两个都是空心环 → 全部被实心度剔除，返回 None（绝不误选）。"""
    img = _patch()
    _ring(img, 30, 20, 6, 2, ROLE_YELLOW)
    _ring(img, 80, 60, 8, 3, PORTAL_CYAN)
    assert find_marker_centroid(img) is None


def _solidity_blob(target_area: int) -> np.ndarray:
    """构造 40x25 外接框、凸包恒为 1000px 的连通块，面积精确等于 target_area。"""
    blob = np.ones((25, 40), dtype=np.uint8)
    remove = 1000 - target_area
    rows = min(20, remove // 10)
    blob[5 : 5 + rows, 20:30] = 0
    for k in range(remove - rows * 10):
        blob[1 + k // 10, 1 + k % 10] = 0
    return blob


def _patch_with_blob(blob: np.ndarray) -> np.ndarray:
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    img[:, :] = (74, 62, 62)
    img[10:35, 10:50][blob > 0] = ROLE_YELLOW
    return img


@pytest.mark.parametrize(("target_area", "expected_found"), [(799, False), (801, True)])
def test_solidity_threshold_boundary(target_area: int, expected_found: bool) -> None:
    """阈值边界：Solidity=0.799 被剔除、0.801 被保留（阈值 0.8）。"""
    blob = _solidity_blob(target_area)
    solidity = _component_solidity(blob)
    assert solidity == pytest.approx(target_area / 1000.0, abs=1e-9)
    found = find_marker_centroid(_patch_with_blob(blob))
    assert (found is not None) is expected_found, (
        f"Solidity={solidity:.3f} 时预期 found={expected_found}，实际 {found is not None}"
    )


def test_solidity_caliber_definition_regression() -> None:
    """口径回归：已知像素集 → 已知凸包 → 已知 Solidity（防口径漂移）。"""
    square = np.ones((10, 10), dtype=np.uint8)
    ring = np.zeros((10, 10), dtype=np.uint8)
    cv2.rectangle(ring, (0, 0), (9, 9), 1, 1)   # 边缘一圈，36 px
    holed = np.ones((10, 10), dtype=np.uint8)
    holed[3:7, 3:7] = 0                          # 中间 4x4 洞，84 px
    assert _component_solidity(square) == 1.0
    assert _component_solidity(ring) == pytest.approx(0.36, abs=1e-9)
    assert _component_solidity(holed) == pytest.approx(0.84, abs=1e-9)


# --------------------------------------------------------- SelfMarkerDetector


def test_marker_detector_default_is_real_yellow_and_source_name() -> None:
    """生产检测器默认色相=真实黄色，source 名称跟随真实颜色。"""
    detector = SelfMarkerDetector()
    text = str(detector)
    assert f"[{HUE_YELLOW_LO},{HUE_YELLOW_HI}]" in text
    assert "[80,102]" not in text, "默认不得使用真实青色（传送门）区间"
    assert SOURCE_SELF_MARKER == "hsv_yellow", "source 名称必须反映真实颜色（黄色）"
