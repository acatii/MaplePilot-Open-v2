"""双维度标定结构测试（任务 A）。

覆盖：
- 同一 map_id 不同内容区尺寸各自独立索引；
- 尺寸不匹配 / 无记录 -> NotCalibratedError；
- 换算越界 -> CoordinateOutOfBounds；
- 双维度记录缺 evidence、evidence 缺 role_visible_position -> 非法；
- 回归：缩放帧（240x164）配 canonical（124x85）mapper 必须抛错，不得输出 y=545。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capture.provider import Frame
from perception.self_locator import MinimapPipeline
from spatial import (
    KNOWN_MAP_BOUNDS,
    AffineMinimapMapper,
    CalibrationEvidence,
    CalibrationTable,
    Coordinate,
    CoordinateOutOfBounds,
    MapBounds,
    MinimapCalibration,
    MinimapMapError,
    NotCalibratedError,
    measured_calibration_table,
)

MAP = "神秘岛 - 王冠之地"
BOUNDS = MapBounds(*KNOWN_MAP_BOUNDS[MAP])
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str) -> np.ndarray:
    return np.load(FIXTURES / f"{name}.npz")["rgb"]


def _frame(rgb: np.ndarray) -> Frame:
    return Frame(data=np.ascontiguousarray(rgb, dtype=np.uint8), source="fixture", captured_at=0.0)


def _evidence(**overrides: object) -> CalibrationEvidence:
    data: dict[str, object] = {
        "frames": 14,
        "residual_px": 0.0,
        "measured_at": "2026-11-08",
        "source": "recorded-fixture",
        "role_visible_position": "平台 #5 左侧（已知世界坐标参考点）",
    }
    data.update(overrides)
    return CalibrationEvidence(**data)  # type: ignore[arg-type]


def _record(
    size: tuple[int, int] = (124, 85),
    **overrides: object,
) -> MinimapCalibration:
    data: dict[str, object] = {
        "origin_x": -940.0,
        "origin_y": -866.0,
        "scale_x": 15.1613,
        "scale_y": 13.0118,
        "flip_y": False,
        "map_id": MAP,
        "content_width": size[0],
        "content_height": size[1],
        "evidence": _evidence(),
        "bounds": BOUNDS,
    }
    data.update(overrides)
    return MinimapCalibration(**data)  # type: ignore[arg-type]


def _table(*records: MinimapCalibration) -> CalibrationTable:
    table = CalibrationTable()
    for record in records:
        table.add(record)
    return table


def test_table_indexes_same_map_by_content_size_independently() -> None:
    """同一地图的 124x85 与 240x164 是两条独立记录，互不覆盖。"""
    small = _record((124, 85))
    large = _record(
        (240, 164),
        origin_x=-1000.0,
        origin_y=-900.0,
        scale_x=7.8,
        scale_y=6.7,
    )
    table = _table(small, large)
    assert len(table) == 2
    assert table.get(MAP, (124, 85)) is small
    assert table.get(MAP, (240, 164)) is large
    assert table.sizes(MAP) == [(124, 85), (240, 164)]
    assert table.require(MAP, (240, 164)).scale_x == pytest.approx(7.8)


def test_table_requires_record_for_size() -> None:
    """只标定过 124x85 时，请求 240x164 必须抛 NotCalibratedError 并列出已标定尺寸。"""
    table = _table(_record((124, 85)))
    with pytest.raises(NotCalibratedError) as excinfo:
        AffineMinimapMapper(table, map_id=MAP, content_size=(240, 164))
    message = str(excinfo.value)
    assert "240x164" in message
    assert "124x85" in message


def test_content_size_mismatch_raises_not_calibrated() -> None:
    """绑定 124x85 的 mapper 收到 240x164 的像素 -> 拒绝（绝不复用别的尺寸）。"""
    mapper = AffineMinimapMapper(_record((124, 85)))
    assert mapper.content_size == (124, 85)
    with pytest.raises(NotCalibratedError):
        mapper.to_world(21.409, 108.409, content_size=(240, 164))
    # 构造期不一致同样拒绝。
    with pytest.raises(NotCalibratedError):
        AffineMinimapMapper(_record((124, 85)), content_size=(240, 164))


def test_world_out_of_bounds_raises_coordinate_out_of_bounds() -> None:
    """缩放坐标用 canonical scale 换算得到 y=545 越出地图 y<=240 -> CoordinateOutOfBounds。"""
    mapper = AffineMinimapMapper(_record((124, 85)))
    with pytest.raises(CoordinateOutOfBounds):
        mapper.to_world(21.409, 108.409)
    # 合法坐标仍正常（角色记录位置 -614,-430 在地图内）。
    point = mapper.to_world(21.409, 33.5)
    assert isinstance(point, Coordinate) and point.is_map
    assert BOUNDS.min_x <= point.x <= BOUNDS.max_x
    assert BOUNDS.min_y <= point.y <= BOUNDS.max_y


def test_record_without_evidence_is_rejected() -> None:
    """双维度记录缺 evidence -> MinimapMapError（含提示 role_visible_position）。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(
            map_id=MAP,
            content_width=124,
            content_height=85,
        )
    table = CalibrationTable()
    with pytest.raises(MinimapMapError):
        table.add(MinimapCalibration(origin_x=1.0, origin_y=2.0))


def test_evidence_without_role_visible_position_is_rejected() -> None:
    """evidence 缺 role_visible_position 字段 -> 非法（字段必须存在，可为空字符串）。"""
    payload = {
        "frames": 10,
        "residual_px": 0.5,
        "measured_at": "2026-11-08",
        "source": "manual",
    }
    with pytest.raises(MinimapMapError) as excinfo:
        CalibrationEvidence.from_dict(payload)
    assert "role_visible_position" in str(excinfo.value)
    # 字段存在但为空字符串是合法的（记录"角色不可见"）。
    evidence = CalibrationEvidence.from_dict({**payload, "role_visible_position": ""})
    assert evidence.role_visible_position == ""
    record = _record((124, 85), evidence=evidence)
    assert record.key == (MAP, 124, 85)


def test_duplicate_record_is_rejected() -> None:
    """同 (map_id, W, H) 不允许静默覆盖。"""
    table = _table(_record((124, 85)))
    with pytest.raises(MinimapMapError, match="重复"):
        table.add(_record((124, 85)))


def test_scaled_fixture_with_canonical_mapper_raises() -> None:
    """回归：缩放帧(240x164) + canonical(124x85) mapper 必须抛错，不能输出 y=545。"""
    frame = _load("scaled_240x164")
    lock = MinimapPipeline().lock(_frame(frame))
    content = lock.content
    assert (content.width, content.height) == (240, 164)
    position = MinimapPipeline().locate(_frame(frame))

    table = _table(_record((124, 85)))
    mapper = AffineMinimapMapper(table, map_id=MAP, content_size=(124, 85))
    with pytest.raises(NotCalibratedError):
        mapper.to_world(
            position.px,
            position.py,
            content_size=(content.width, content.height),
        )

def test_bounds_tolerance_accepts_edge_and_near_edge_points() -> None:
    """bounds 校验容差 ±5 world：边界点/容差内通过，真正越界仍拒绝。"""
    record = _record((124, 85), origin_x=0.0, origin_y=0.0, scale_x=1.0, scale_y=1.0)
    mapper = AffineMinimapMapper(record)
    # 任务要求：(-940,240) 与 (940,-866) 必须通过
    assert mapper.to_world(-940, 240) == Coordinate.map_point(-940, 240)
    assert mapper.to_world(940, -866) == Coordinate.map_point(940, -866)
    # 容差内：min_x-5 / max_y+5
    assert mapper.to_world(-945, 0) == Coordinate.map_point(-945, 0)
    assert mapper.to_world(0, 245) == Coordinate.map_point(0, 245)
    # 超出容差：min_x-6 / max_y+6 必须拒绝
    with pytest.raises(CoordinateOutOfBounds):
        mapper.to_world(-946, 0)
    with pytest.raises(CoordinateOutOfBounds):
        mapper.to_world(0, 246)

def test_measured_calibration_table_record_and_mapper() -> None:
    """任务 E：实测标定记录已写入，且表模式 mapper 的换算与实测一致。"""
    table = measured_calibration_table()
    record = table.require("神秘岛 - 王冠之地", (124, 85))
    assert record.flip_y is False
    assert (record.content_width, record.content_height) == (124, 85)
    assert record.evidence is not None
    assert record.evidence.frames == 4
    assert record.evidence.residual_px <= 0.5
    assert "delta" in record.evidence.source or "挂点" in record.evidence.source
    assert record.bounds is not None

    mapper = AffineMinimapMapper(table, map_id="神秘岛 - 王冠之地", content_size=(124, 85))
    # 传送门(-863,-29) 预测像素 vs 实测像素，误差必须 <0.5px
    predicted = mapper.to_minimap(Coordinate.map_point(-863, -29))
    measured = (6.793, 59.345)
    error = ((predicted[0] - measured[0]) ** 2 + (predicted[1] - measured[1]) ** 2) ** 0.5
    assert error < 0.5, f"传送门换算误差 {error:.3f}px 超过 0.5px"
    # R1 顶端像素 -> 角色中心世界坐标（绳端 -534 + delta 15.1 ≈ -519）
    world = mapper.to_world(66.5, 28.5)
    # 拟合参数在 R1_top 的 x 残差约 2.86 world（拟合值 84.14 → 84）；
    # 关键是 y：绳端 -534 经 delta=+15.1 修正后为角色中心 -519。
    assert abs(world.x - 87) <= 4
    assert world.y == -519
