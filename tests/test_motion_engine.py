"""被动测速与动态刹车距离。"""

from __future__ import annotations

import pytest

from loop.motion_engine import (
    MotionEngine,
    MotionProfile,
    PassiveSpeedEstimator,
)


def test_no_sample_before_threshold() -> None:
    """不足 0.5s 且不足 3px 时不得结算。"""
    estimator = PassiveSpeedEstimator()
    assert estimator.update(direction=1, x=0.0, now=0.0) is None
    assert estimator.update(direction=1, x=2.0, now=0.3) is None
    assert estimator.speed is None


def test_settles_by_distance() -> None:
    """累计位移达到 3px 可以提前结算。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    sample = estimator.update(direction=1, x=3.5, now=0.4)

    assert sample is not None and sample.accepted
    assert sample.velocity == pytest.approx(3.5 / 0.4)


def test_settles_by_time() -> None:
    """按住满 0.5s 结算。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    sample = estimator.update(direction=1, x=50.0, now=0.5)

    assert sample is not None and sample.accepted
    assert sample.velocity == pytest.approx(100.0)
    assert estimator.speed == pytest.approx(100.0)


def test_ema_formula() -> None:
    """v_ema = 0.8 * 旧值 + 0.2 * 新样本。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    estimator.update(direction=1, x=50.0, now=0.5)  # 100

    # 结算后窗口从 (50, 0.5) 重新开始。
    estimator.update(direction=1, x=150.0, now=1.0)  # 200
    assert estimator.speed == pytest.approx(0.8 * 100.0 + 0.2 * 200.0)
    assert estimator.sample_count == 2


def test_ema_is_clamped() -> None:
    """异常大的样本不得把 EMA 冲出合法区间。"""
    estimator = PassiveSpeedEstimator(v_max=150.0)
    estimator.update(direction=1, x=0.0, now=0.0)
    estimator.update(direction=1, x=50.0, now=0.5)  # 100

    estimator.update(direction=1, x=1050.0, now=1.0)  # 2000
    assert estimator.speed == pytest.approx(150.0)


def test_wall_sample_is_discarded() -> None:
    """位移 < 2px 判为撞墙，样本丢弃，EMA 保持为空。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    sample = estimator.update(direction=1, x=1.0, now=0.6)

    assert sample is not None
    assert sample.accepted is False
    assert sample.reason == "wall"
    assert estimator.speed is None
    assert estimator.sample_count == 0


def test_wall_does_not_poison_existing_ema() -> None:
    """已有 EMA 时，撞墙样本同样不能把它拉低。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    estimator.update(direction=1, x=50.0, now=0.5)  # 100

    estimator.update(direction=1, x=50.5, now=1.2)  # 撞墙
    assert estimator.speed == pytest.approx(100.0)
    assert estimator.sample_count == 1


def test_dirty_sample_is_ignored() -> None:
    """脏样本（掉血/卡帧）不参与 EMA。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    sample = estimator.update(direction=1, x=50.0, now=0.5, clean=False)

    assert sample is not None and not sample.accepted
    assert sample.reason == "dirty"
    assert estimator.speed is None


def test_direction_change_settles_previous_window() -> None:
    """换向时结算旧窗口；不足门槛的短窗口不产生样本。"""
    estimator = PassiveSpeedEstimator()
    estimator.update(direction=1, x=0.0, now=0.0)
    assert estimator.update(direction=-1, x=2.0, now=0.1) is None
    estimator.update(direction=-1, x=-48.0, now=0.6)  # 50px / 0.5s = 100
    assert estimator.speed == pytest.approx(100.0)


def test_confidence_levels() -> None:
    estimator = PassiveSpeedEstimator()
    assert estimator.confidence == "low"
    estimator.update(direction=1, x=0.0, now=0.0)
    for index in range(8):
        estimator.update(direction=1, x=(index + 1) * 50.0, now=(index + 1) * 0.5)
    assert estimator.sample_count == 8
    assert estimator.confidence == "high"


def test_rejects_bad_direction() -> None:
    estimator = PassiveSpeedEstimator()
    with pytest.raises(ValueError):
        estimator.update(direction=2, x=0.0, now=0.0)


class _FixedSpeed(PassiveSpeedEstimator):
    """测试用：直接给一个固定速度。"""

    def __init__(self, speed: float) -> None:
        super().__init__()
        self._v_ema = speed


def test_brake_distance_formula() -> None:
    engine = MotionEngine(
        _FixedSpeed(100.0),
        MotionProfile(v_max=500.0, decel=200.0, latency=0.02),
    )
    # 100*0.02 + 100^2/(2*200) = 2 + 25 = 27
    assert engine.brake_distance() == pytest.approx(27.0)


def test_brake_coefficient_scales_distance() -> None:
    engine = MotionEngine(
        _FixedSpeed(100.0),
        MotionProfile(v_max=500.0, decel=200.0, latency=0.02),
    )
    engine.set_brake_coefficient(0.85)
    assert engine.brake_distance() == pytest.approx(27.0 * 0.85)


def test_should_release_uses_dynamic_distance() -> None:
    engine = MotionEngine(
        _FixedSpeed(100.0),
        MotionProfile(v_max=500.0, decel=200.0, latency=0.02),
    )
    assert engine.should_release(27.0) is True
    assert engine.should_release(27.1) is False
    with pytest.raises(ValueError):
        engine.should_release(-1.0)


def test_effective_deceleration_falls_back_to_speed() -> None:
    """没有实测减速度时，退化为「按当前速度 1 秒停住」。"""
    engine = MotionEngine(_FixedSpeed(80.0), MotionProfile(v_max=500.0))
    assert engine.effective_deceleration() == pytest.approx(80.0)
