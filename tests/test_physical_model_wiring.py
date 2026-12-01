"""决策 1 的接线测试：验证 `use_physical_model` 真的从 CLI 传到 `MotionController`。

**为什么必须写这个**：AGENTS.md 3.4 记录过两次"原型写完但没接入生产"的病根。
只测 `PositionTracker` 本身不够，必须证明它被 `ClosedLoopRunner` 真的用上了。
"""
from __future__ import annotations

import inspect

import pytest

from loop.position_tracker import PositionTracker, PositionTrackerConfig
from loop.runner import ClosedLoopRunner, MotionConfig, MotionController
from tests.test_closed_loop import _build_runner

# ---------- 构造层：开关默认关闭 ----------


def test_motion_controller_defaults_to_differencing() -> None:
    """默认必须走旧的差分法（增量式改造纪律：不改变历史行为）。"""
    controller = MotionController(MotionConfig())
    assert controller.use_physical_model is False
    assert controller.tracker is None


def test_motion_controller_switch_enables_tracker() -> None:
    """打开开关后必须真的持有 PositionTracker。"""
    controller = MotionController(MotionConfig(), use_physical_model=True)
    assert controller.use_physical_model is True
    assert isinstance(controller.tracker, PositionTracker)


def test_motion_controller_accepts_custom_tracker_config() -> None:
    """可注入自定义量化步长。"""
    cfg = PositionTrackerConfig(measurement_step_px=40.0)
    controller = MotionController(
        MotionConfig(), use_physical_model=True, tracker_config=cfg
    )
    assert controller.tracker is not None
    assert controller.tracker.config.measurement_step_px == pytest.approx(40.0)


# ---------- 闭环层：参数能透传 ----------


def test_closed_loop_runner_accepts_physical_model_flag() -> None:
    """ClosedLoopRunner 构造签名必须接受该开关。"""
    sig = inspect.signature(ClosedLoopRunner.__init__)
    assert "use_physical_model" in sig.parameters
    assert "tracker_config" in sig.parameters
    # 默认必须是 False
    assert sig.parameters["use_physical_model"].default is False


def test_runner_wires_physical_model_into_motion_controller() -> None:
    """**核心接线测试**：runner 必须把它传给 MotionController。"""
    runner, _backend, _capture, _validator = _build_runner(
        use_physical_model=True
    )
    motion = runner._motion  # noqa: SLF001 - 接线测试必须检查内部
    assert motion.use_physical_model is True
    assert isinstance(motion.tracker, PositionTracker)


def test_runner_defaults_to_old_estimator() -> None:
    """不传开关时，runner 内部仍是旧差分法。"""
    runner, _backend, _capture, _validator = _build_runner()
    motion = runner._motion  # noqa: SLF001
    assert motion.use_physical_model is False
    assert motion.tracker is None


# ---------- 行为层：物理模式真的在推进位置 ----------


def test_physical_mode_advances_position_between_observations() -> None:
    """物理模式下，即使观测不变，位置也持续推进（这是与差分法的本质区别）。"""
    controller = MotionController(MotionConfig(), use_physical_model=True)
    controller.decide(current_x=100.0, target_x=500.0, now=0.0)
    tracker = controller.tracker
    assert tracker is not None
    positions = []
    for i in range(1, 15):
        controller.decide(current_x=100.0, target_x=500.0, now=i * 0.016)
        positions.append(tracker.position)
    # 位置必须单调前进
    assert all(
        b is not None and a is not None and b >= a - 1e-9
        for a, b in zip(positions, positions[1:], strict=False)
    )
    assert positions[-1] is not None
    assert positions[-1] > 100.0


def test_differencing_mode_position_does_not_advance() -> None:
    """对照组：差分模式下没有"连续位置"概念，tracker 为 None。"""
    controller = MotionController(MotionConfig())
    for i in range(1, 15):
        controller.decide(current_x=100.0, target_x=500.0, now=i * 0.016)
    assert controller.tracker is None
    # 差分法的速度会因为观测不变而衰减为 0
    assert abs(controller.velocity) < 1e-6


def test_direction_is_written_back_to_tracker() -> None:
    """decide() 必须把方向回写给 tracker，否则物理积分不知道按了什么键。"""
    controller = MotionController(MotionConfig(), use_physical_model=True)
    controller.decide(current_x=100.0, target_x=500.0, now=0.0)
    tracker = controller.tracker
    assert tracker is not None
    # 目标在右边 -> 应该按右键
    assert tracker.direction == 1

    controller2 = MotionController(MotionConfig(), use_physical_model=True)
    controller2.decide(current_x=500.0, target_x=100.0, now=0.0)
    tracker2 = controller2.tracker
    assert tracker2 is not None
    assert tracker2.direction == -1


def test_reset_clears_tracker() -> None:
    """reset 必须同时清空 tracker。"""
    controller = MotionController(MotionConfig(), use_physical_model=True)
    controller.decide(current_x=100.0, target_x=500.0, now=0.0)
    controller.decide(current_x=100.0, target_x=500.0, now=0.1)
    controller.reset()
    tracker = controller.tracker
    assert tracker is not None
    assert tracker.position is None
    assert tracker.velocity == 0.0


# ---------- 回归：旧路径完全不受影响 ----------


def test_differencing_predicted_stop_unchanged() -> None:
    """旧差分法的预测停车点公式必须与改造前一致。"""
    controller = MotionController(MotionConfig())
    decision = controller.decide(current_x=100.0, target_x=200.0, now=0.0)
    # 首帧速度为 0，停车点就是当前位置
    assert decision.stop_x == pytest.approx(100.0)
    assert decision.velocity == pytest.approx(0.0)
