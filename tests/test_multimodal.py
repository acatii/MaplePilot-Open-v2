"""`MultimodalFusion` 接口单测（决策 3：多模态定位）。

重点验证：**不注入主视口数据时，行为与现在完全一致**（零风险）。
"""
from __future__ import annotations

import pytest

from spatial.coordinate import SYSTEM_MAP, SYSTEM_VIEWPORT, Coordinate
from spatial.multimodal import (
    FusedPosition,
    FusionError,
    MultimodalFusion,
    ViewportCalibration,
    ViewportSample,
    ViewportSource,
)


def _map(x: int = 1000, y: int = -200) -> Coordinate:
    return Coordinate(x=x, y=y, system=SYSTEM_MAP)


# ---------- 零风险核心：默认透传 ----------


def test_no_viewport_returns_minimap_unchanged() -> None:
    """**核心**：没有主视口数据时，输出必须与输入完全相同。"""
    fusion = MultimodalFusion()
    src = _map()
    result = fusion.fuse(src, None)
    assert result.world == src
    assert result.used_viewport is False
    assert result.viewport_offset == 0.0
    assert result.source == "minimap"


def test_low_confidence_viewport_is_ignored() -> None:
    """置信度低于阈值时不融合（防止误检污染）。"""
    fusion = MultimodalFusion(min_confidence=0.8)
    src = _map()
    weak = ViewportSample(char_screen_x=700.0, char_screen_y=400.0, confidence=0.3)
    result = fusion.fuse(src, weak, ViewportCalibration())
    assert result.used_viewport is False
    assert result.world == src


def test_fusion_result_always_carries_map_system() -> None:
    """融合结果必须始终带 system="map"（硬约束 3）。"""
    fusion = MultimodalFusion()
    result = fusion.fuse(_map(), None)
    assert result.world.system == SYSTEM_MAP


# ---------- 融合公式 ----------


def test_fusion_applies_offset() -> None:
    """融合公式：world_x = minimap_x + (char_x - center_x) * scale。"""
    fusion = MultimodalFusion()
    calib = ViewportCalibration(px_to_world_scale=1.0, screen_center_x=640.0)
    sample = ViewportSample(char_screen_x=740.0, char_screen_y=400.0)
    result = fusion.fuse(_map(1000), sample, calib)
    # 740 - 640 = 100 px * 1.0 = 100 world px
    assert result.world.x == 1100
    assert result.viewport_offset == pytest.approx(100.0)
    assert result.used_viewport is True


def test_fusion_with_non_unit_scale() -> None:
    """非 1:1 缩放时必须乘系数。"""
    fusion = MultimodalFusion()
    calib = ViewportCalibration(px_to_world_scale=2.0, screen_center_x=640.0)
    sample = ViewportSample(char_screen_x=690.0, char_screen_y=400.0)
    result = fusion.fuse(_map(1000), sample, calib)
    # (690-640)=50 px * 2.0 = 100 world px
    assert result.world.x == 1100


def test_fusion_negative_offset() -> None:
    """角色在屏幕中心左侧时，偏移为负。"""
    fusion = MultimodalFusion()
    calib = ViewportCalibration(px_to_world_scale=1.0, screen_center_x=640.0)
    sample = ViewportSample(char_screen_x=590.0, char_screen_y=400.0)
    result = fusion.fuse(_map(1000), sample, calib)
    assert result.world.x == 950
    assert result.viewport_offset == pytest.approx(-50.0)


def test_fusion_preserves_y() -> None:
    """融合只改 X，Y 保持小地图给的绝对 Y（主视口 Y 暂不使用）。"""
    fusion = MultimodalFusion()
    calib = ViewportCalibration(px_to_world_scale=1.0, screen_center_x=640.0)
    sample = ViewportSample(char_screen_x=740.0, char_screen_y=999.0)
    result = fusion.fuse(_map(1000, -200), sample, calib)
    assert result.world.y == -200


def test_fusion_source_records_origin() -> None:
    """融合后 source 必须记录主视口来源（审计用）。"""
    fusion = MultimodalFusion()
    calib = ViewportCalibration()
    sample = ViewportSample(char_screen_x=700.0, char_screen_y=400.0, source="nameplate")
    result = fusion.fuse(_map(), sample, calib)
    assert result.source == "minimap+nameplate"


# ---------- 参数校验 ----------


def test_missing_calibration_raises() -> None:
    """有主视口数据但缺标定时必须报错（不能静默用默认值）。"""
    fusion = MultimodalFusion()
    sample = ViewportSample(char_screen_x=700.0, char_screen_y=400.0)
    with pytest.raises(FusionError, match="ViewportCalibration"):
        fusion.fuse(_map(), sample, None)


def test_viewport_coordinate_rejected() -> None:
    """传入 viewport 坐标必须被拒绝（硬约束 3：禁止跨系统静默换算）。"""
    fusion = MultimodalFusion()
    bad = Coordinate(x=10, y=20, system=SYSTEM_VIEWPORT)
    with pytest.raises(FusionError, match="map 坐标系"):
        fusion.fuse(bad, None)


def test_non_coordinate_rejected() -> None:
    """非 Coordinate 必须被拒绝。"""
    fusion = MultimodalFusion()
    with pytest.raises(FusionError, match="必须是 Coordinate"):
        fusion.fuse((10, 20), None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_min_confidence_out_of_range(bad: float) -> None:
    """min_confidence 必须在 [0,1]。"""
    with pytest.raises(FusionError):
        MultimodalFusion(min_confidence=bad)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_calibration_scale_must_be_positive(bad: float) -> None:
    """px_to_world_scale 必须为正。"""
    with pytest.raises(FusionError):
        ViewportCalibration(px_to_world_scale=bad)


def test_sample_rejects_nan() -> None:
    """采样坐标不能是 NaN。"""
    with pytest.raises(FusionError):
        ViewportSample(char_screen_x=float("nan"), char_screen_y=0.0)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_sample_confidence_range(bad: float) -> None:
    """采样置信度必须在 [0,1]。"""
    with pytest.raises(FusionError):
        ViewportSample(char_screen_x=0.0, char_screen_y=0.0, confidence=bad)


# ---------- Protocol 契约 ----------


def test_viewport_source_is_runtime_checkable() -> None:
    """ViewportSource 必须是可运行时检查的 Protocol。"""

    class FakeSource:
        def sample(self, frame: object) -> ViewportSample | None:
            return None

    assert isinstance(FakeSource(), ViewportSource)


def test_fused_position_defaults() -> None:
    """FusedPosition 的默认值符合预期。"""
    coord = _map()
    pos = FusedPosition(world=coord, minimap_world=coord)
    assert pos.used_viewport is False
    assert pos.viewport_offset == 0.0
    assert pos.source == "minimap"
