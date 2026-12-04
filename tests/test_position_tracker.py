"""`PositionTracker` 的确定性单测（决策 1）。

所有测试**不依赖真实时钟**（显式传 `now`）、**不依赖随机**，
给定输入序列，输出必须完全可预测。
"""
from __future__ import annotations

import math

import pytest

from loop.position_tracker import (
    DEFAULT_MEASUREMENT_STEP_PX,
    DEFAULT_REANCHOR_STEPS,
    PositionTracker,
    PositionTrackerConfig,
)

STEP = 15.85
V_MAX = 125.0 * 100.0 / 100.0


def _tracker(**kwargs) -> PositionTracker:
    return PositionTracker(PositionTrackerConfig(**kwargs))


# ---------- 配置校验 ----------


def test_default_measurement_step_matches_our_calibration() -> None:
    """默认量化步长必须是我们实测的 15.85，不是 AI3 的 40.0。"""
    assert DEFAULT_MEASUREMENT_STEP_PX == pytest.approx(15.85)
    assert PositionTrackerConfig().measurement_step_px == pytest.approx(15.85)


def test_default_reanchor_steps_is_two() -> None:
    """稀疏校正阈值默认 2 步（AI3 同款倍数，非具体像素值）。"""
    assert DEFAULT_REANCHOR_STEPS == pytest.approx(2.0)


def test_v_max_matches_measured_value() -> None:
    """默认移速 100% 时满速 = 125.0 world px/s（与 default.toml 对齐）。"""
    assert PositionTrackerConfig().v_max == pytest.approx(125.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("push_accel", 0.0),
        ("push_accel", -1.0),
        ("drag_accel", 0.0),
        ("max_speed", 0.0),
        ("speed_percent", 0.0),
        ("measurement_step_px", 0.0),
        ("reanchor_steps", 0.0),
        ("max_dt_seconds", 0.0),
    ],
)
def test_config_rejects_non_positive(field: str, value: float) -> None:
    """非正数参数必须被拒绝。"""
    with pytest.raises(ValueError):
        PositionTrackerConfig(**{field: value})


def test_config_rejects_nan() -> None:
    """NaN 必须被拒绝。"""
    with pytest.raises(ValueError):
        PositionTrackerConfig(push_accel=math.nan)


# ---------- 物理积分 ----------


def test_first_observation_anchors_without_velocity() -> None:
    """首次观测直接锚定，速度仍为 0。"""
    tracker = _tracker()
    v = tracker.observe(100.0, 0.0)
    assert v == 0.0
    assert tracker.position == pytest.approx(100.0)


def test_accelerates_toward_v_max_while_holding() -> None:
    """持续按住 -> 速度单调增加到上限。

    观测按真实量化跳变（角色真在走），否则会被判定为"按住但没动"。
    """
    tracker = _tracker()
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    speeds: list[float] = []
    # 真实位置按 v_max 前进，观测是它的量化值
    for i in range(1, 16):
        t = i * 0.016
        true_x = 0.5 * 1500.0 * t * t if t < V_MAX / 1500.0 else V_MAX * (t - V_MAX / 3000.0)
        obs = round(true_x / STEP) * STEP
        speeds.append(tracker.observe(obs, t))
    # 单调不减
    assert all(b >= a - 1e-9 for a, b in zip(speeds, speeds[1:], strict=False))
    # 最终达到 v_max
    assert speeds[-1] == pytest.approx(V_MAX, abs=1e-6)


def test_acceleration_matches_push_accel() -> None:
    """加速度必须等于 push_accel：v = a*t。"""
    tracker = _tracker(push_accel=1000.0)
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    v = tracker.observe(0.0, 0.1)  # 100ms
    assert v == pytest.approx(100.0, abs=1e-6)


def test_decelerates_after_release() -> None:
    """松开后按 drag_accel 减速到 0。"""
    tracker = _tracker(drag_accel=500.0)
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(0.0, 0.2)  # 加速到 v_max
    tracker.set_direction(0)
    v = tracker.observe(0.0, 0.4)  # 再 200ms
    assert v == pytest.approx(0.0, abs=1e-6)


def test_position_advances_even_without_observation_change() -> None:
    """**核心**：观测不变时位置仍要推进（这是与差分法的根本区别）。"""
    tracker = _tracker()
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    # 喂 20 帧完全相同的观测（模拟量化未跨格）
    for i in range(1, 21):
        tracker.observe(100.0, i * 0.016)
    # 位置必须已经离开 100.0
    assert tracker.position is not None
    assert tracker.position > 100.0


def test_no_drift_when_direction_is_zero_and_still() -> None:
    """松开且观测不变 -> 速度清零，位置不再漂移。"""
    tracker = _tracker()
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    for i in range(1, 11):
        tracker.observe(100.0, i * 0.016)
    tracker.set_direction(0)
    # 静止足够久
    tracker.observe(100.0, 0.5)
    assert tracker.velocity == pytest.approx(0.0, abs=1e-6)
    frozen = tracker.position
    tracker.observe(100.0, 0.6)
    assert tracker.position == pytest.approx(frozen, abs=1e-6)


def test_dt_is_clamped_to_max() -> None:
    """超长 dt 必须被钳制，避免速度被带飞。"""
    tracker = _tracker(max_dt_seconds=0.25)
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(0.0, 10.0)  # dt=10s，应钳到 0.25s
    assert abs(tracker.velocity) <= V_MAX + 1e-9


# ---------- 稀疏量化校正 ----------


def test_small_deviation_does_not_reanchor() -> None:
    """偏差小于 2 个量化步长 -> **不**硬拉回（这是核心设计）。"""
    tracker = _tracker()
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(100.0, 0.016)
    before = tracker.position
    # 观测跳到 +1 步，偏差 1 步 < 2 步阈值
    tracker.observe(100.0 + STEP, 0.032)
    assert tracker.position is not None
    # 位置不应被硬拉到观测值
    assert tracker.position != pytest.approx(100.0 + STEP)
    assert tracker.position == pytest.approx(before + tracker.velocity * 0.016, abs=1e-6)


def test_large_deviation_triggers_reanchor() -> None:
    """偏差超过 2 个量化步长 -> 硬拉回并清速度（真实跳变）。"""
    tracker = _tracker()
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(100.0, 0.016)
    # 观测跳到 +5 步，远超阈值
    tracker.observe(100.0 + STEP * 5.0, 0.032)
    assert tracker.position == pytest.approx(100.0 + STEP * 5.0)
    assert tracker.velocity == pytest.approx(0.0)


def test_reanchor_threshold_is_configurable() -> None:
    """阈值倍数可配：设 1.0 时，1 步偏差就触发重锚。"""
    tracker = _tracker(reanchor_steps=1.0)
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(100.0, 0.016)
    tracker.observe(100.0 + STEP * 1.5, 0.032)
    assert tracker.position == pytest.approx(100.0 + STEP * 1.5)


def test_explicit_reanchor_resets_velocity() -> None:
    """显式重锚可清零速度。"""
    tracker = _tracker()
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(0.0, 0.2)
    assert tracker.velocity > 0.0
    tracker.reanchor(500.0, reset_velocity=True)
    assert tracker.position == pytest.approx(500.0)
    assert tracker.velocity == pytest.approx(0.0)


# ---------- 阻挡判定 ----------


def test_blocked_when_holding_but_observation_frozen() -> None:
    """持续按住但观测长期不动 -> 判定被阻挡，速度归零。

    注意：偏差达到 2 个量化步长会先触发"重锚"（真实跳变假设）。
    因此这里用较小的 reanchor_steps 隔离出阻挡判定本身。
    """
    tracker = _tracker(reanchor_steps=1000.0)
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    for i in range(1, 40):
        tracker.observe(100.0, i * 0.016)
    assert tracker.blocked is True
    assert tracker.velocity == pytest.approx(0.0)


def test_blocked_clears_on_release() -> None:
    """松开方向键解除阻挡锁存。"""
    tracker = _tracker(reanchor_steps=1000.0)
    tracker.observe(100.0, 0.0)
    tracker.set_direction(1)
    for i in range(1, 40):
        tracker.observe(100.0, i * 0.016)
    assert tracker.blocked is True
    tracker.set_direction(0)
    assert tracker.blocked is False


# ---------- 预测接口（与 VelocityEstimator 保持一致） ----------


def test_predicted_stop_formula_matches_velocity_estimator() -> None:
    """预测停车点公式必须与旧实现完全一致（保证 A/B 可比）。"""
    tracker = _tracker()
    x, v, delay, drag = 100.0, 100.0, 0.025, 900.0
    expected = x + v * delay + (v * v) / (2.0 * drag)
    assert tracker.predicted_stop(x, v, input_delay=delay) == pytest.approx(expected)


def test_predicted_stop_handles_negative_velocity() -> None:
    """负速度时滑行距离仍为正（对称）。"""
    tracker = _tracker()
    x, v, delay, drag = 100.0, -100.0, 0.025, 900.0
    expected = x + v * delay - (v * v) / (2.0 * drag)
    assert tracker.predicted_stop(x, v, input_delay=delay) == pytest.approx(expected)


def test_brake_seconds_matches_formula() -> None:
    """刹车时间 = |v|/drag + input_delay。"""
    tracker = _tracker()
    assert tracker.brake_seconds(90.0, input_delay=0.025) == pytest.approx(0.1 + 0.025)


def test_brake_seconds_zero_when_no_velocity() -> None:
    """零速度刹车时间为 input_delay。"""
    tracker = _tracker()
    assert tracker.brake_seconds(0.0, input_delay=0.025) == pytest.approx(0.025)


# ---------- 确定性 / 可复现 ----------


def test_same_input_sequence_produces_identical_output() -> None:
    """同样输入 -> 同样输出（确定性保证）。"""
    def run() -> list[float]:
        tracker = _tracker()
        tracker.observe(0.0, 0.0)
        tracker.set_direction(1)
        out = []
        for i in range(1, 51):
            out.append(tracker.observe(float(i // 8) * STEP, i * 0.016))
        return out

    assert run() == run()


def test_reset_clears_everything() -> None:
    """reset 后回到初始状态。"""
    tracker = _tracker()
    tracker.observe(0.0, 0.0)
    tracker.set_direction(1)
    tracker.observe(0.0, 0.5)
    tracker.reset()
    assert tracker.position is None
    assert tracker.velocity == 0.0
    assert tracker.direction == 0
    assert tracker.blocked is False


def test_nan_observation_is_ignored() -> None:
    """NaN 观测不破坏状态。"""
    tracker = _tracker()
    tracker.observe(100.0, 0.0)
    before = tracker.position
    tracker.observe(math.nan, 0.016)
    assert tracker.position == pytest.approx(before)
