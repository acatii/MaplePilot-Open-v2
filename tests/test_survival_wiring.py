"""保命层接线（2A-1B）：阈值、跳过条件、抢占顺序与装配。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from capture.provider import CAPTURE_SOURCE_MOCK, Frame, Roi
from core import load_config
from loop.survival import HealthMonitor, SurvivalGuard
from loop.wiring import wire_runtime

ROOT = Path(__file__).resolve().parents[1]


class _RecordingKeyState:
    """记录 sync 调用顺序的假 KeyStateManager。"""

    def __init__(self) -> None:
        self.calls: list[set[str]] = []

    def sync(self, keys) -> None:
        self.calls.append(set(keys))


def _black_frame(size: int = 20) -> Frame:
    data = np.zeros((size, size, 3), dtype=np.uint8)
    return Frame(data=data, source=CAPTURE_SOURCE_MOCK, captured_at=0.0)


def _guard(**kwargs) -> SurvivalGuard:
    defaults = dict(
        hp_reader=lambda _frame: 0.9,
        key_state=_RecordingKeyState(),
        sleep=lambda _s: None,
    )
    defaults.update(kwargs)
    return SurvivalGuard(HealthMonitor(low_ratio=0.5), **defaults)


# ---------------------------------------------------------------- 阈值边界


def test_hp_threshold_boundary_is_inclusive() -> None:
    """HP 恰好等于阈值（50%）要喝药，高于阈值不喝。"""
    at_threshold = _guard(hp_reader=lambda _f: 0.5).check(_black_frame())
    above = _guard(hp_reader=lambda _f: 0.5001).check(_black_frame())
    assert at_threshold is not None and at_threshold.drink is True
    assert above is not None and above.drink is False


def test_mp_threshold_is_reserved_only() -> None:
    """MP 读取器本轮只预留，装配后必须保持 None。"""
    config = load_config(root=ROOT, env={}, local_path="")
    wiring = wire_runtime(config)
    assert wiring.mp_reader is None


# ---------------------------------------------------------------- 跳过条件


def test_without_hp_reader_skips_everything() -> None:
    """未注入 hp_reader：不检查、不按键。"""
    key_state = _RecordingKeyState()
    guard = SurvivalGuard(HealthMonitor(), key_state=key_state)
    assert guard.enabled is False
    assert guard.check(_black_frame()) is None
    assert key_state.calls == []


def test_without_roi_skips_white_border_check() -> None:
    """未注入 ROI / 裁剪器：黑帧也不得触发白边误判。"""
    guard = _guard(hp_reader=lambda _f: 0.9)
    for _ in range(5):
        action = guard.check(_black_frame())
        assert action is not None
        assert action.needs_relocalize is False
    assert guard.border_fail_streak == 0


def test_white_border_triggers_relocalize_only_after_three_frames() -> None:
    """白边连续失败 3 帧才要求重新定位（前两帧容错）。"""
    guard = _guard(hp_roi=Roi(left=0, top=0, width=20, height=20))
    first = guard.check(_black_frame())
    second = guard.check(_black_frame())
    third = guard.check(_black_frame())
    assert first is not None and first.needs_relocalize is False
    assert second is not None and second.needs_relocalize is False
    assert third is not None and third.needs_relocalize is True
    assert guard.border_fail_streak == 3


# ---------------------------------------------------------------- 抢占顺序


def test_drink_releases_direction_before_potion() -> None:
    """必须先释放方向键（空集合），再按喝药键，最后再清空。"""
    key_state = _RecordingKeyState()
    guard = _guard(hp_reader=lambda _f: 0.1, key_state=key_state)
    action = guard.check(_black_frame())
    assert action is not None and action.drink is True
    assert key_state.calls == [set(), {"potion_hp"}, set()]


def test_relocalize_releases_direction_without_drinking() -> None:
    """只要求重新定位时也必须先释放方向键，且不按喝药键。"""
    key_state = _RecordingKeyState()
    guard = _guard(hp_roi=Roi(left=0, top=0, width=20, height=20), key_state=key_state)
    guard.check(_black_frame())
    guard.check(_black_frame())
    key_state.calls.clear()
    action = guard.check(_black_frame())
    assert action is not None and action.needs_relocalize is True
    assert key_state.calls == [set()]


# ---------------------------------------------------------------- 装配


def test_wire_runtime_builds_survival_with_config_thresholds() -> None:
    config = load_config(root=ROOT, env={}, local_path="")
    roi = Roi(left=0, top=0, width=10, height=10)
    wiring = wire_runtime(config, hp_reader=lambda _f: 0.9, hp_roi=roi)
    assert wiring.health_monitor is not None
    assert wiring.health_monitor.low_ratio == 0.5
    assert wiring.survival is not None and wiring.survival.enabled is True
    assert wiring.hp_roi is roi


def test_wire_runtime_without_reader_keeps_survival_dormant() -> None:
    config = load_config(root=ROOT, env={}, local_path="")
    wiring = wire_runtime(config)
    assert wiring.survival is not None
    assert wiring.survival.enabled is False


def test_runner_has_both_survival_anchors() -> None:
    """结构守卫：两个锚点都必须真正调用保命层，防止接线被删。"""
    source = (ROOT / "loop" / "runner.py").read_text(encoding="utf-8")
    assert source.count("self._survival.check(") >= 3, "保命层调用点不足"
    assert "self._last_locate_frame = frame" in source
