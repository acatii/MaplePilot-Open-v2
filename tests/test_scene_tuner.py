"""分场景档位学习器：选档、EMA、熔断回滚与 1.0B 免疫。"""

from __future__ import annotations

import pytest

from decision.scene_tuner import SceneTuner


class StubRng:
    """可编程随机源：替代 RandomSource 做确定性测试。"""

    def __init__(self, *, chance_value: bool = False, pick_first: bool = True) -> None:
        self.chance_value = chance_value
        self.pick_first = pick_first
        self.chance_calls: list[float] = []
        self.choice_calls: list[tuple[float, ...]] = []

    def chance(self, probability: float) -> bool:
        self.chance_calls.append(probability)
        return self.chance_value

    def choice(self, seq):  # type: ignore[no-untyped-def]
        options = tuple(seq)
        self.choice_calls.append(options)
        return options[0] if self.pick_first else options[-1]


def test_default_tiers_and_base() -> None:
    tuner = SceneTuner(rng=StubRng())
    assert tuner.tiers == (0.85, 0.95, 1.0, 1.05, 1.15)
    assert tuner.base_factor == 1.0
    assert tuner.current == 1.0


def test_exploit_picks_highest_score() -> None:
    tuner = SceneTuner(rng=StubRng(chance_value=False))
    tuner.update(1.0, factor=0.95)
    assert tuner.select(now=0.0) == pytest.approx(0.95)


def test_tie_defaults_to_base() -> None:
    tuner = SceneTuner(rng=StubRng(chance_value=False))
    assert tuner.select(now=0.0) == pytest.approx(1.0)


def test_explore_picks_adjacent_tier() -> None:
    rng = StubRng(chance_value=True, pick_first=True)
    tuner = SceneTuner(rng=rng)
    assert tuner.select(now=0.0) == pytest.approx(0.95)
    assert rng.chance_calls == pytest.approx([0.1])
    assert rng.choice_calls[-1] == pytest.approx((0.95, 1.05))


def test_score_ema_formula() -> None:
    tuner = SceneTuner(rng=StubRng())
    tuner.update(1.0, factor=0.95)
    assert tuner.state(0.95).score == pytest.approx(0.3)
    tuner.update(0.5, factor=0.95)
    assert tuner.state(0.95).score == pytest.approx(0.7 * 0.3 + 0.3 * 0.5)


def test_dirty_sample_does_not_update_score() -> None:
    tuner = SceneTuner(rng=StubRng())
    tuner.update(1.0, factor=0.95, clean=False)
    assert tuner.state(0.95).score == pytest.approx(0.0)


def test_circuit_breaker_after_three_failures() -> None:
    tuner = SceneTuner(rng=StubRng(chance_value=False))
    tuner.select(now=0.0)

    assert tuner.record_failure(factor=0.95, now=10.0) is False
    assert tuner.record_failure(factor=0.95, now=20.0) is False
    assert tuner.record_failure(factor=0.95, now=30.0) is True

    state = tuner.state(0.95)
    assert state.cooldown_until == pytest.approx(330.0)
    assert state.fail_streak == 0
    assert tuner.current == pytest.approx(1.0)
    assert tuner.is_available(0.95, now=100.0) is False
    assert tuner.is_available(0.95, now=330.1) is True


def test_base_never_cools_down() -> None:
    tuner = SceneTuner(rng=StubRng(chance_value=False))
    for moment in range(10):
        assert tuner.record_failure(factor=1.0, now=float(moment)) is False
    assert tuner.is_available(1.0, now=0.0) is True
    assert tuner.state(1.0).cooldown_until == pytest.approx(0.0)
    assert tuner.select(now=0.0) == pytest.approx(1.0)


def test_all_non_base_cooling_still_returns_base() -> None:
    tuner = SceneTuner(rng=StubRng(chance_value=False))
    for factor in (0.85, 0.95, 1.05, 1.15):
        for _ in range(3):
            tuner.record_failure(factor=factor, now=0.0)

    assert tuner.available_tiers(now=1.0) == [1.0]
    assert tuner.select(now=1.0) == pytest.approx(1.0)


def test_explore_without_available_neighbour_falls_back() -> None:
    """相邻档位都在冷却时，试探不得崩溃，退回利用策略。"""
    rng = StubRng(chance_value=True)
    tuner = SceneTuner(rng=rng)
    for factor in (0.95, 1.05):
        for _ in range(3):
            tuner.record_failure(factor=factor, now=0.0)
    assert tuner.select(now=1.0) == pytest.approx(1.0)
    assert rng.choice_calls == []


def test_unknown_factor_raises_value_error_not_index_error() -> None:
    tuner = SceneTuner(rng=StubRng())
    with pytest.raises(ValueError):
        tuner.update(1.0, factor=1.30)


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        SceneTuner(tiers=())
    with pytest.raises(ValueError):
        SceneTuner(tiers=(0.9, 1.1))


def test_default_random_source_is_enabled() -> None:
    """不注入 rng 时也要能正常选档（拟人化默认开启）。"""
    tuner = SceneTuner()
    assert tuner.select(now=0.0) in tuner.tiers


def test_cooldown_persists_across_restart(tmp_path) -> None:
    """熔断冷却必须落盘：重启进程不能绕过 5 分钟冷却。"""
    path = tmp_path / "scene_tuner_state.json"
    wall = [1000.0]
    tuner = SceneTuner(
        rng=StubRng(), state_path=path, wall_clock=lambda: wall[0]
    )
    for _ in range(3):
        tuner.record_failure(factor=0.95, now=10.0)
    assert path.is_file()

    # 模拟重启：墙上时钟只过了 10 秒，剩余冷却约 290 秒。
    wall[0] += 10.0
    revived = SceneTuner(
        rng=StubRng(), state_path=path, wall_clock=lambda: wall[0]
    )
    assert revived.is_available(0.95, now=0.0) is False
    assert revived.is_available(0.95, now=291.0) is True
    # 1.0B 基准档永远可用，重启也不受影响。
    assert revived.is_available(1.0, now=0.0) is True
