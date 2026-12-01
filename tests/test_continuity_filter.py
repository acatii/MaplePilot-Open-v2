"""阶段 4 实战修复：空间连续性过滤（Spatial Continuity Filter）测试。

实战现象：站在绳索/平地上时，小地图坐标在 (836,-728) 与 (690,-675) 之间
疯狂横跳，跨度 140+ px，最后变成 null。根因是小地图上不止一个黄色元素
（地面、绳索、NPC 高亮都可能命中黄色掩码），逐帧独立取"最大连通块"
会在两个候选之间来回选中不同的那个，再叠加坐标换算就是"角色瞬移"。

过滤规则：

- 帧间位移 <= max_jump_px：正常接受；
- 帧间位移 > max_jump_px 且置信度没有明显提升：抛 SelfMarkerNotFound，
  **绝不能把噪声当成瞬移**；
- 置信度确实明显提升时放行（真实的快速移动 / 真的换了目标）；
- 被拒绝的帧绝不写入历史（否则下一帧会以噪声为基准继续漂）。

这里直接对过滤器做单元测试，而不是"画两个黄点再检测"：外框定位器在黄点
移动时会跟着微调 ROI，间接测法会把定位器的行为混进来，噪声大且不可控。
过滤器的输入是 SelfPosition，直接构造它才是精确的测法。
"""

from __future__ import annotations

import pytest

from perception.self_locator import (
    DEFAULT_CONFIDENCE_GAIN,
    DEFAULT_MAX_JUMP_PX,
    SOURCE_SELF_MARKER,
    MinimapFrameLocator,
    MinimapRoi,
    SelfLocator,
    SelfLocatorError,
    SelfMarkerDetector,
    SelfMarkerNotFound,
    SelfPosition,
)
from tests.test_self_locator import _make_frame

ROI = MinimapRoi(left=400, top=20, width=200, height=200, confidence=0.9, source="test")


def _pos(x: float, y: float, confidence: float = 0.7) -> SelfPosition:
    """构造一个位于小地图内、给定置信度的定位结果。"""
    return SelfPosition(
        minimap_x=x,
        minimap_y=y,
        minimap=ROI,
        confidence=confidence,
        source=SOURCE_SELF_MARKER,
        dot_area=81,
        dot_bbox=(int(x) - 5, int(y) - 5, 11, 11),
    )


def test_first_frame_is_always_accepted() -> None:
    """首帧没有历史可比对，必须无条件接受（否则程序永远启动不了）。"""
    detector = SelfMarkerDetector()
    assert detector.last_position is None
    accepted = detector._apply_continuity_filter(_pos(60, 120))
    assert accepted.minimap_x == 60
    assert detector.last_position is not None


def test_small_step_is_accepted() -> None:
    """真实的小幅移动（<= max_jump_px）必须正常接受。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120))
    accepted = detector._apply_continuity_filter(_pos(75, 135))  # 位移约 21px
    assert accepted.minimap_x == 75
    assert detector.last_position.minimap_x == 75


def test_jump_at_threshold_is_accepted() -> None:
    """恰好等于阈值的位移必须接受（边界闭合，避免误杀真实移动）。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120))
    accepted = detector._apply_continuity_filter(_pos(90, 120))  # 正好 30px
    assert accepted.minimap_x == 90


def test_teleport_without_confidence_gain_is_rejected() -> None:
    """**核心回归测试**：同质量黄点突然跳到 140px 外 -> 必须拒绝。

    这就是实战中 (836,-728) <-> (690,-675) 横跳的等价场景：两个候选
    都是真实存在的黄色元素，置信度相当，谁在当帧更大就选谁。
    过滤前会直接返回跳变后的坐标（表现为角色瞬移）；过滤后必须抛错。
    """
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120))
    with pytest.raises(SelfMarkerNotFound, match="定位跳变"):
        detector._apply_continuity_filter(_pos(180, 120))  # 140px，置信度相同


def test_jump_with_lower_confidence_is_rejected() -> None:
    """跳变且置信度更低 -> 更该拒绝。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120, confidence=0.8))
    with pytest.raises(SelfMarkerNotFound, match="定位跳变"):
        detector._apply_continuity_filter(_pos(180, 120, confidence=0.6))


def test_jump_with_insufficient_gain_is_rejected() -> None:
    """置信度提升不够（低于 confidence_gain）时仍必须拒绝。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120, confidence=0.6))
    with pytest.raises(SelfMarkerNotFound, match="定位跳变"):
        detector._apply_continuity_filter(_pos(180, 120, confidence=0.65))  # +0.05


def test_jump_with_sufficient_gain_is_accepted() -> None:
    """置信度提升达到阈值时放行：可能是真的换了更清晰的目标。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120, confidence=0.55))
    accepted = detector._apply_continuity_filter(_pos(180, 120, confidence=0.95))
    assert accepted.minimap_x == 180


def test_rejected_frame_does_not_corrupt_history() -> None:
    """被拒绝的帧绝不能写入历史，否则下一帧会以噪声为基准继续漂。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120))
    with pytest.raises(SelfMarkerNotFound):
        detector._apply_continuity_filter(_pos(180, 120))
    # 历史必须还停在 (60,120)，所以回到附近仍然正常。
    assert detector.last_position is not None
    assert detector.last_position.minimap_x == 60
    accepted = detector._apply_continuity_filter(_pos(65, 125))
    assert accepted.minimap_x == 65


def test_alternating_noise_cannot_ping_pong() -> None:
    """**实战场景复现**：两个候选交替出现时必须拒绝，不能来回横跳。

    过滤前：帧 1 选 A、帧 2 选 B、帧 3 又选 A …… 坐标在两点间反复跳，
    换算到 world 就是 (836,-728) <-> (690,-675)。
    过滤后：只有首帧被接受，之后每一次跳变都被拒（历史不被污染），
    所以位置稳定停在 A，不会出现任何一次"瞬移"。
    """
    detector = SelfMarkerDetector()
    a = detector._apply_continuity_filter(_pos(40, 40, confidence=0.70))
    assert a.minimap_x == 40
    rejected = 0
    for _ in range(5):
        with pytest.raises(SelfMarkerNotFound, match="定位跳变"):
            detector._apply_continuity_filter(_pos(180, 180, confidence=0.70))
        rejected += 1
        # 回到 A 附近必须能继续（历史没被 B 污染）。
        detector._apply_continuity_filter(_pos(42, 42, confidence=0.70))
    assert rejected == 5
    assert detector.last_position.minimap_x == 42


def test_reset_tracking_clears_history() -> None:
    """换地图/重新标定后必须能清空历史，否则新地图首帧会被误拒。"""
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(60, 120))
    detector.reset_tracking()
    assert detector.last_position is None
    accepted = detector._apply_continuity_filter(_pos(180, 120))
    assert accepted.minimap_x == 180


def test_default_thresholds_match_design() -> None:
    """默认阈值：30px / 0.12 置信度增益（改动需同步改文档与实测结论）。"""
    assert DEFAULT_MAX_JUMP_PX == 30.0
    assert DEFAULT_CONFIDENCE_GAIN == 0.12
    detector = SelfMarkerDetector()
    assert detector.max_jump_px == 30.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_jump_px": 0.0}, "max_jump_px 必须为正"),
        ({"max_jump_px": -1.0}, "max_jump_px 必须为正"),
        ({"confidence_gain": -0.1}, "confidence_gain 必须落在"),
        ({"confidence_gain": 1.5}, "confidence_gain 必须落在"),
    ],
)
def test_invalid_filter_params_are_rejected(kwargs: dict, match: str) -> None:
    """非法参数必须在构造时就报错，不能带病运行。"""
    with pytest.raises(SelfLocatorError, match=match):
        SelfMarkerDetector(**kwargs)


def test_filter_is_wired_into_detect() -> None:
    """detect() 必须真的走过滤器（否则改了等于没改）。"""
    import inspect

    source = inspect.getsource(SelfMarkerDetector.detect)
    assert "_apply_continuity_filter" in source


def test_detect_updates_history_on_real_frame() -> None:
    """端到端：真实合成帧走完 detect() 后历史必须被更新。"""
    from tests.test_self_locator import _make_frame

    frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(frame)
    detector = SelfMarkerDetector()
    assert detector.last_position is None
    detector.detect(frame, roi)
    assert detector.last_position is not None
    # 同一帧重复检测：位置不变，必须继续被接受（闭环每轮都重新定位）。
    second = detector.detect(frame, roi)
    assert abs(second.minimap_x - detector.last_position.minimap_x) <= 2


def test_known_limitation_slow_drift_is_not_blocked() -> None:
    """**已知取舍**：每步 < 30px 的缓慢漂移不会被拦住。

    单步 25px 连续 5 次 = 125px 漂移，每步都在阈值内所以放行。
    这是有意的：过紧会误杀真实移动（角色单帧确实能走 20+px），
    而实战横跳是 140px 的单帧跳变，30px 阈值已能拦住。
    这里记录行为，防止有人误以为它同时能防缓慢漂移。
    """
    detector = SelfMarkerDetector()
    detector._apply_continuity_filter(_pos(20, 100))
    for step in range(1, 6):
        accepted = detector._apply_continuity_filter(_pos(20 + step * 25, 100))
        assert accepted.minimap_x == 20 + step * 25

# ------------------------------------------------- 外框误判回退（实战修复）


def test_locator_falls_back_to_last_minimap_when_frame_misjudged() -> None:
    """外框定位器偶发误判时，用上一次成功的外框重试黄点检测。

    实测现象：8 帧里 3 次把 518x518 的小地图报成 203x203，真实黄点落在
    误判框外，表现为"间歇性定位为 null"。回退能救回这些帧。
    """
    frame = _make_frame(marker=(60, 120))
    good_roi = MinimapFrameLocator().locate(frame)
    locator = SelfLocator()
    first = locator.locate(frame)
    assert locator.last_minimap is not None

    # 构造一个"误判"的小地图：明显小于真实框，黄点不在其中。
    bad_roi = MinimapRoi(
        left=good_roi.left + 200,
        top=good_roi.top + 200,
        width=60,
        height=60,
        confidence=0.9,
        source="misjudged",
    )
    retried = locator._retry_with_last_minimap(
        frame, bad_roi, SelfMarkerNotFound("测试用：误判框内无黄点")
    )
    assert abs(retried.minimap_x - first.minimap_x) <= 2
    assert abs(retried.minimap_y - first.minimap_y) <= 2
    assert retried.minimap is not None


def test_locator_does_not_fall_back_without_history() -> None:
    """没有历史时不能回退：必须如实报错，不能凭空猜一个位置。"""
    frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(frame)
    locator = SelfLocator()
    assert locator.last_minimap is None
    with pytest.raises(SelfMarkerNotFound, match="测试用"):
        locator._retry_with_last_minimap(
            frame, roi, SelfMarkerNotFound("测试用：无历史")
        )


def test_locator_does_not_fall_back_when_marker_really_lost() -> None:
    """角色真的丢失时两个框都找不到黄点 -> 必须如实报错。

    这是回退逻辑的安全边界：只有"旧框能找到"才说明是新框误判。
    """
    good_frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(good_frame)
    locator = SelfLocator()
    locator.locate(good_frame)

    empty_frame = _make_frame(marker=None)
    with pytest.raises(SelfMarkerNotFound, match="测试用"):
        locator._retry_with_last_minimap(
            empty_frame, roi, SelfMarkerNotFound("测试用：角色真丢了")
        )


def test_locator_reset_tracking_clears_both_layers() -> None:
    """reset_tracking 必须同时清空外框历史与黄点历史。"""
    frame = _make_frame(marker=(60, 120))
    locator = SelfLocator()
    locator.locate(frame)
    assert locator.last_minimap is not None
    assert locator.marker_detector.last_position is not None
    locator.reset_tracking()
    assert locator.last_minimap is None
    assert locator.marker_detector.last_position is None