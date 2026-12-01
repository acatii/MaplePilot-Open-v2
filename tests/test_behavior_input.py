"""阶段 2：behavior 输入层单元测试。

覆盖验收要求：
- 固定种子下 humanizer 输出逐字节可复现；
- 关闭随机时 humanizer 退化为直线 / 固定间隔；
- 启用随机时输出非直线、间隔非常数；
- 随机源之外的 random 调用被禁止（由 tests/test_stage2_constraints.py 静态校验）。
"""

from __future__ import annotations

import math

import pytest

from behavior.input_humanizer import BehaviorProfile, InputHumanizer, Point, plan_to_bytes
from behavior.random_source import RandomSource

START = Point(100.0, 400.0)
END = Point(900.0, 120.0)


def _humanizer(seed: int = 20261102, enabled: bool = True) -> InputHumanizer:
    return InputHumanizer(random_source=RandomSource(seed=seed, enabled=enabled))


def test_random_source_same_seed_reproducible() -> None:
    """同一 seed 的随机序列逐元素一致。"""
    first = RandomSource(seed=42)
    second = RandomSource(seed=42)
    left = [first.uniform(0.0, 1.0) for _ in range(20)]
    right = [second.uniform(0.0, 1.0) for _ in range(20)]
    assert left == right


def test_random_source_different_seed_differs() -> None:
    assert RandomSource(seed=1).uniform(0.0, 1.0) != RandomSource(seed=2).uniform(0.0, 1.0)


def test_random_source_reseed_restarts_sequence() -> None:
    source = RandomSource(seed=7)
    first = [source.uniform(0.0, 1.0) for _ in range(5)]
    source.reseed(7)
    assert [source.uniform(0.0, 1.0) for _ in range(5)] == first


def test_random_source_disabled_is_deterministic() -> None:
    """关闭随机后所有取值退化为确定值。"""
    source = RandomSource(seed=99, enabled=False)
    assert source.uniform(1.0, 3.0) == 2.0
    assert source.normal(mu=5.0, sigma=2.0) == 5.0
    assert source.lognormal(0.0, 1.0) == 1.0
    assert source.randint(1, 5) == 3
    assert source.chance(0.9) is False


def test_random_source_rejects_bad_arguments() -> None:
    source = RandomSource(seed=0)
    with pytest.raises(ValueError):
        source.uniform(2.0, 1.0)
    with pytest.raises(ValueError):
        source.lognormal(0.0, -1.0)
    with pytest.raises(ValueError):
        source.chance(1.5)
    with pytest.raises(ValueError):
        source.choice([])


def test_humanizer_byte_reproducible_with_fixed_seed() -> None:
    """验收门：固定种子下 humanizer 输出逐字节可复现。"""
    first = _humanizer()
    second = _humanizer()
    assert plan_to_bytes(first.keystroke_plan(["z", "x", "c", "up"])) == plan_to_bytes(
        second.keystroke_plan(["z", "x", "c", "up"])
    )
    assert first.move_path(START, END) == second.move_path(START, END)


def test_humanizer_trajectory_reproducible_across_instances() -> None:
    first = _humanizer(seed=11).move_path(START, END)
    second = _humanizer(seed=11).move_path(START, END)
    assert first == second
    assert len(first) == BehaviorProfile().path_points + 1


def test_humanizer_disabled_random_is_straight_line() -> None:
    """验收门：关闭随机时退化为直线（所有采样点共线）。"""
    humanizer = _humanizer(enabled=False)
    path = humanizer.move_path(START, END)
    dx, dy = END.x - START.x, END.y - START.y
    for point in path:
        cross = (point.x - START.x) * dy - (point.y - START.y) * dx
        assert abs(cross) < 1e-6, f"采样点 {point} 偏离直线"


def test_humanizer_disabled_random_is_fixed_interval() -> None:
    """验收门：关闭随机时按键间隔固定、时长固定。"""
    plan = _humanizer(enabled=False).keystroke_plan(["a", "b", "c", "d"])
    profile = BehaviorProfile()
    assert plan[0].delay_before == profile.reaction_median
    assert {step.delay_before for step in plan[1:]} == {profile.key_interval_base}
    assert {step.hold_duration for step in plan} == {profile.key_hold_base}
    assert {step.micro_pause for step in plan} == {0.0}


def test_humanizer_enabled_random_is_not_straight_line() -> None:
    """验收门：启用随机时轨迹必须非直线。"""
    path = _humanizer().move_path(START, END)
    dx, dy = END.x - START.x, END.y - START.y
    distance = math.hypot(dx, dy)
    deviations = [
        abs((point.x - START.x) * dy - (point.y - START.y) * dx) / distance for point in path
    ]
    assert max(deviations) > 1.0, f"轨迹过于接近直线，最大偏移 {max(deviations)}"


def test_humanizer_enabled_random_has_variable_intervals() -> None:
    """验收门：启用随机时间隔与时长非常数。"""
    plan = _humanizer().keystroke_plan(["z", "x", "c", "v", "b"])
    intervals = {step.delay_before for step in plan}
    holds = {step.hold_duration for step in plan}
    assert len(intervals) > 1, f"按键间隔为常数：{intervals}"
    assert len(holds) > 1, f"按键时长为常数：{holds}"


def test_humanizer_reaction_time_is_lognormal_median() -> None:
    """反应时间围绕配置中位数波动，且始终为正。"""
    humanizer = _humanizer()
    samples = [humanizer.reaction_time() for _ in range(200)]
    assert all(value > 0.0 for value in samples)
    median = sorted(samples)[len(samples) // 2]
    profile = BehaviorProfile()
    assert 0.5 * profile.reaction_median < median < 2.0 * profile.reaction_median


def test_humanizer_micro_pause_within_bounds() -> None:
    profile = BehaviorProfile()
    humanizer = _humanizer()
    values = [humanizer.micro_pause() for _ in range(200)]
    for value in values:
        assert value == 0.0 or profile.micro_pause_min <= value <= profile.micro_pause_max
    assert any(value > 0.0 for value in values), "微停顿从未触发"


def test_humanizer_rejects_bad_profile() -> None:
    with pytest.raises(ValueError):
        BehaviorProfile(path_points=0)
    with pytest.raises(ValueError):
        BehaviorProfile(micro_pause_probability=1.5)
    with pytest.raises(ValueError):
        BehaviorProfile(micro_pause_min=0.5, micro_pause_max=0.1)


def test_humanizer_rejects_bad_key() -> None:
    with pytest.raises(ValueError):
        _humanizer().key_hold_duration("  ")
