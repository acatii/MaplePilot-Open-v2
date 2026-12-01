"""巡逻虚拟网格、血条白边自检与低血喝药决策。"""

from __future__ import annotations

import numpy as np
import pytest

from loop.patrol import PatrolPlanner, VirtualGrid
from loop.survival import HealthMonitor, check_white_border


def test_grid_indexing_and_clamping() -> None:
    grid = VirtualGrid(cols=3, rows=2)
    assert grid.size == 6
    assert grid.index_of(0.0, 0.0) == 0
    assert grid.index_of(1.0, 1.0) == 5
    assert grid.index_of(-1.0, 2.0) == 3  # u 钳到 0，v 钳到最大行
    assert grid.index_of(2.0, 2.0) == 5


def test_next_target_is_oldest_cell() -> None:
    grid = VirtualGrid(cols=3, rows=2)
    grid.mark_visit(0.1, 0.1, now=1.0)  # index 0
    grid.mark_visit(0.5, 0.1, now=2.0)  # index 1

    assert grid.stalest_index() == 2
    target = grid.next_target()
    assert target.index == 2
    assert target.u == pytest.approx(2.5 / 3.0)
    assert target.v == pytest.approx(0.25)


def test_freshness_ema() -> None:
    grid = VirtualGrid(cols=3, rows=2)
    grid.mark_visit(0.1, 0.1, now=1.0)
    assert grid.freshness_of(0) == pytest.approx(0.2)
    grid.mark_visit(0.1, 0.1, now=2.0)
    assert grid.freshness_of(0) == pytest.approx(0.8 * 0.2 + 0.2)


def test_after_full_sweep_returns_to_earliest() -> None:
    grid = VirtualGrid(cols=3, rows=2)
    for index in range(grid.size):
        center = grid.center_of(index)
        grid.mark_visit(center.u, center.v, now=float(index + 1))

    assert grid.next_target().index == 0


def test_patrol_falls_back_to_sweep_when_unlocated() -> None:
    planner = PatrolPlanner(VirtualGrid(cols=3, rows=2))
    first = planner.next_target(located=False, now=0.0)
    second = planner.next_target(located=False, now=0.1)
    assert (first.index, second.index) == (0, 1)


def test_patrol_uses_ledger_when_located() -> None:
    planner = PatrolPlanner(VirtualGrid(cols=3, rows=2))
    planner.observe(0.1, 0.1, now=1.0)
    assert planner.next_target(located=True, now=2.0).index == 1


def _frame(value: int, size: int = 20) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_white_border_pass() -> None:
    result = check_white_border(_frame(255))
    assert result.ok is True
    assert result.border_ratio == pytest.approx(1.0)


def test_white_border_missing() -> None:
    result = check_white_border(_frame(0))
    assert result.ok is False
    assert result.reason == "border_missing"


def test_white_border_too_small() -> None:
    result = check_white_border(_frame(255, size=4), border_px=2)
    assert result.ok is False
    assert result.reason == "too_small"


def test_white_border_empty() -> None:
    result = check_white_border(np.zeros((0, 0, 3), dtype=np.uint8))
    assert result.ok is False
    assert result.reason == "empty"


@pytest.mark.parametrize(
    ("hp", "expected_reason"),
    [(0.1, "critical"), (0.2, "critical"), (0.45, "low"), (0.46, "healthy"), (1.0, "healthy")],
)
def test_potion_decision_thresholds(hp: float, expected_reason: str) -> None:
    monitor = HealthMonitor()
    decision = monitor.decide(hp)
    assert decision.reason == expected_reason
    assert decision.delay_seconds == 0.0


def test_low_hp_drinks_without_delay() -> None:
    decision = HealthMonitor().decide(0.1)
    assert decision.drink is True
    assert decision.delay_seconds == 0.0


def test_unreliable_bar_requires_relocalize() -> None:
    decision = HealthMonitor().decide(0.1, bar_ok=False)
    assert decision.drink is False
    assert decision.needs_relocalize is True
    assert decision.reason == "bar_unreliable"


def test_no_potion_available_does_not_drink() -> None:
    decision = HealthMonitor().decide(0.1, potion_available=False)
    assert decision.drink is False
    assert decision.reason == "critical_no_potion"


def test_invalid_hp_ratio_rejected() -> None:
    monitor = HealthMonitor()
    with pytest.raises(ValueError):
        monitor.decide(-0.1)
    with pytest.raises(ValueError):
        monitor.decide(1.1)


def test_invalid_thresholds_rejected() -> None:
    with pytest.raises(ValueError):
        HealthMonitor(low_ratio=0.2, critical_ratio=0.5)
