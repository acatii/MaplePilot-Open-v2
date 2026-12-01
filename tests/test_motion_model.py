"""运动模型与脱困键安全的专项测试（2026-11-29 方案 B）。

这一组测试守三条铁律，任何一条被破坏都必须在这里失败：

1. **脱困键必须走 keymap**：绝不能出现 Space（YOUR_CLIENT_TITLE 里 Space 是 NPC 对话键，
   按下去会把角色卡进对话框）。
2. **持续按住 + 预测刹车**：物理模型的数值必须与 AI3 标定一致。
3. **卡死判定必须宽容**：默认 2.5 秒，且必须同时满足"已按键"与"位置静止"。
"""

from __future__ import annotations

import pytest

from loop.runner import (
    DEFAULT_BRAKE_MIN_SPEED,
    DEFAULT_DRAG_ACCEL,
    DEFAULT_JUMP_KEY,
    DEFAULT_MAX_SPEED,
    DEFAULT_PUSH_ACCEL,
    DEFAULT_SPEED_PERCENT,
    DEFAULT_STUCK_TIMEOUT_SECONDS,
    DEFAULT_VELOCITY_EMA_ALPHA,
    MAX_KEY_HOLD_SECONDS,
    MotionConfig,
    MotionController,
    VelocityEstimator,
)

# --------------------------------------------------------------- 物理模型


def test_v_max_matches_ai3_calibration() -> None:
    """满速 = 125 * 103 / 100 = 128.75 world px/s（AI3 world_filter.py:76-90）。"""
    config = MotionConfig()
    assert config.v_max == pytest.approx(128.75)


def test_predicted_stop_lead_matches_research_report() -> None:
    """满速松手的超前量必须是 12.43 world px（调研报告第三节的实测值）。

    这个数字是三段之和：
      v*input_delay = 128.75 * 0.025 = 3.22
      v^2/(2*drag)  = 128.75^2 / 1800 = 9.21
    合计 12.43 world px ≈ 0.784 小地图像素。
    """
    config = MotionConfig()
    estimator = VelocityEstimator(config)
    lead = estimator.predicted_stop(0.0, config.v_max)
    assert lead == pytest.approx(12.43, abs=0.02)


def test_brake_seconds_matches_physics() -> None:
    """满速刹车时长 = 128.75/900 + 0.025 = 0.168s（AI3 movement_control.py:77）。"""
    config = MotionConfig()
    estimator = VelocityEstimator(config)
    assert estimator.brake_seconds(config.v_max) == pytest.approx(0.1681, abs=0.001)


def test_defaults_are_the_documented_ones() -> None:
    """默认值必须与调研报告一致，防止有人"顺手调一下"改坏标定。"""
    config = MotionConfig()
    assert config.push_accel == DEFAULT_PUSH_ACCEL == 1500.0
    assert config.drag_accel == DEFAULT_DRAG_ACCEL == 900.0
    assert config.max_speed == DEFAULT_MAX_SPEED == 125.0
    assert config.speed_percent == DEFAULT_SPEED_PERCENT == 103.0
    assert config.velocity_alpha == DEFAULT_VELOCITY_EMA_ALPHA


def test_motion_config_rejects_nonpositive_accel() -> None:
    """加速度必须为正：0 会让预测停车点算出 inf。"""
    with pytest.raises(Exception, match="push_accel"):
        MotionConfig(push_accel=0.0)
    with pytest.raises(Exception, match="drag_accel"):
        MotionConfig(drag_accel=-1.0)


def test_motion_config_rejects_bad_alpha() -> None:
    """EMA 系数必须落在 (0, 1]。"""
    with pytest.raises(Exception, match="velocity_alpha"):
        MotionConfig(velocity_alpha=0.0)
    with pytest.raises(Exception, match="velocity_alpha"):
        MotionConfig(velocity_alpha=1.5)


def test_velocity_estimator_rejects_position_jumps() -> None:
    """单帧位移过大（定位跳变）必须被丢弃，不能污染速度估计。"""
    estimator = VelocityEstimator(MotionConfig())
    estimator.observe(0.0, 0.0)
    # 1 帧跳 5000 world px：远超 v_max*3，应被丢弃。
    velocity = estimator.observe(5000.0, 0.016)
    assert velocity == pytest.approx(0.0)


def test_velocity_estimator_tracks_steady_motion() -> None:
    """匀速移动时估计值应收敛到真实速度附近。"""
    estimator = VelocityEstimator(MotionConfig())
    dt = 0.016
    speed = 100.0
    x = 0.0
    for step in range(40):
        estimator.observe(x, step * dt)
        x += speed * dt
    assert estimator.velocity == pytest.approx(speed, rel=0.25)


# --------------------------------------------------------- 预测刹车控制器


def test_controller_presses_when_far_from_target() -> None:
    """远离目标时必须持续按住（不是脉冲）。"""
    controller = MotionController(MotionConfig())
    decision = controller.decide(current_x=0.0, target_x=500.0, now=0.0)
    assert decision.key == "right"
    assert decision.reason == "continuous_travel"


def test_controller_releases_when_predicted_stop_passes_target() -> None:
    """**核心行为**：预测停车点已越过目标时必须松手。

    这正是"顺滑"的来源：不是走到目标才松手，而是算出来会到就松手。
    """
    controller = MotionController(MotionConfig())
    controller.estimator._last_x = 0.0
    controller.estimator._last_t = 0.0
    controller.estimator._velocity = 128.75
    # 目标只差 5 world px，而满速滑行要 12.43 px -> 必然越过。
    decision = controller.decide(current_x=0.0, target_x=5.0, now=0.016)
    assert decision.key is None
    assert decision.reason in ("predicted_stop", "decelerating")


def test_controller_keeps_pressing_when_stop_point_short() -> None:
    """预测停车点还没到目标时必须继续按住。"""
    controller = MotionController(MotionConfig())
    controller.estimator._last_x = 0.0
    controller.estimator._last_t = 0.0
    controller.estimator._velocity = 128.75
    decision = controller.decide(current_x=0.0, target_x=100.0, now=0.016)
    assert decision.key == "right"


def test_controller_goes_left_for_negative_error() -> None:
    """目标在左边时按 left。"""
    controller = MotionController(MotionConfig())
    decision = controller.decide(current_x=100.0, target_x=0.0, now=0.0)
    assert decision.key == "left"


def test_controller_settles_when_arrived_and_slow() -> None:
    """已到位且速度低 -> 松手稳定观察，不再按键。"""
    controller = MotionController(MotionConfig())
    controller.estimator._last_x = 100.0
    controller.estimator._last_t = 0.0
    controller.estimator._velocity = 0.0
    decision = controller.decide(
        current_x=100.0, target_x=100.5, now=0.016, tolerance=1.0
    )
    assert decision.key is None
    assert decision.reason == "settling"


def test_controller_does_not_brake_at_very_low_speed() -> None:
    """低速时直接松手即可，不必进入刹车流程（避免反复进出刹车态）。"""
    controller = MotionController(MotionConfig())
    controller.estimator._last_x = 0.0
    controller.estimator._last_t = 0.0
    controller.estimator._velocity = DEFAULT_BRAKE_MIN_SPEED * 0.5
    decision = controller.decide(current_x=0.0, target_x=0.5, now=0.016, tolerance=1.0)
    assert decision.key is None


# ------------------------------------------------------------ 脱困键安全


def test_default_jump_key_is_never_space() -> None:
    """**铁律**：默认脱困键绝不能是 Space。

    【2026-11-29 真机事故】YOUR_CLIENT_TITLE 里 Space 是 NPC 对话键。
    旧代码脱困时按 Space，直接把角色卡进对话框——比卡住更糟。
    """
    assert DEFAULT_JUMP_KEY != "space"
    assert DEFAULT_JUMP_KEY == "alt"


def test_escape_key_prefers_keymap_over_constant() -> None:
    """注入了 keymap 时，脱困键必须读 keymap，而不是常量。"""
    from tests.test_closed_loop import _build_runner  # noqa: PLC0415

    runner, _, _, _ = _build_runner()
    runner._keymap = {"jump": "altleft", "up": "up"}
    assert runner.resolve_escape_key("jump") == "altleft"
    assert runner.resolve_escape_key("up") == "up"


def test_escape_key_falls_back_to_constant_without_keymap() -> None:
    """未注入 keymap 时退回常量，且仍然不是 Space。"""
    from tests.test_closed_loop import _build_runner  # noqa: PLC0415

    runner, _, _, _ = _build_runner()
    runner._keymap = {}
    assert runner.resolve_escape_key("jump") == DEFAULT_JUMP_KEY != "space"


# ------------------------------------------------------------ 卡死宽容度


def test_stuck_timeout_is_ai3_compatible() -> None:
    """卡死宽容度必须是 2.5 秒（对标 AI3 settings.py:127）。

    【旧实现的错误】"连续 3 次 x 每次约 100ms" ≈ 0.3 秒，紧 8 倍。
    角色起步要 86ms 才到满速，旧阈值会把起步误判成卡死。
    """
    assert DEFAULT_STUCK_TIMEOUT_SECONDS == 2.5


def test_pulse_hold_cap_is_still_02_seconds() -> None:
    """**安全基线不能被顺手放宽**：单次脉冲上限仍是 0.2 秒。

    持续按住用的是独立的 DEFAULT_MAX_SUSTAIN_SECONDS，两者不可混为一谈。
    """
    assert MAX_KEY_HOLD_SECONDS == 0.2

def test_loop_step_allows_sustained_hold_but_not_unbounded() -> None:
    """持续模式的 hold_seconds 上限是 2.0 秒，脉冲模式仍是 0.2 秒。

    【2026-11-29 真机前发现的崩溃点】LoopStep 原本硬卡 0.2 秒，
    而方案 B 走 50 世界单位就会产生 hold_seconds=0.336，
    直接抛 LoopError 让整个闭环崩溃。用 sustain 标记区分两种语义，
    而不是简单把上限调大——那会让脉冲模式的安全基线一起失效。
    """
    from loop.runner import DEFAULT_MAX_SUSTAIN_SECONDS, LoopStep
    from spatial.coordinate import Coordinate

    base = {
        "index": 1,
        "world": Coordinate.map_point(100, 100),
        "target": Coordinate.map_point(150, 100),
        "dx": 50,
        "dy": 0,
        "key": "right",
        "reason": "continuous_travel",
        "world_after": Coordinate.map_point(148, 100),
        "stuck": False,
        "jump_key": None,
        "jump_hold_seconds": 0.0,
        "confidence": 0.92,
        "source": "mock",
        "minimap_x": 10.0,
        "minimap_y": 10.0,
        "minimap_shift": 3.0,
    }
    # 持续模式：0.336 秒合法（这是方案 B 的真实值）。
    step = LoopStep(hold_seconds=0.336, sustain=True, **base)
    assert step.hold_seconds == pytest.approx(0.336)
    # 脉冲模式：同样的值必须被拒绝。
    with pytest.raises(Exception, match="hold_seconds"):
        LoopStep(hold_seconds=0.336, sustain=False, **base)
    # 持续模式也不能无限：超过 2.0 秒仍拒绝。
    with pytest.raises(Exception, match="hold_seconds"):
        LoopStep(hold_seconds=DEFAULT_MAX_SUSTAIN_SECONDS + 0.1, sustain=True, **base)