"""`ScrollAwareLocator` 单测（2A-2）：停顿时间窗、reset 基线、stuck 透传、异常契约。"""

from __future__ import annotations

import numpy as np
import pytest

from capture.provider import Frame
from loop.scroll_locator import (
    DEFAULT_LOW_SCORE,
    DEFAULT_PAUSE_AFTER_S,
    ScrollAwareLocator,
    ScrollLocatorError,
)
from perception.self_locator import MarkerFix, MinimapRoi, SelfMarkerNotFound

SIZE = 120
BOX = MinimapRoi(left=0, top=0, width=SIZE, height=SIZE, confidence=1.0, source="manual")


class _Clock:
    """可拨动的假时钟，避免真 time.sleep。"""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


class _FakeLocator:
    """返回固定 MarkerFix；dot 可在每次调用前改。"""

    def __init__(self, dot: tuple[float, float] = (30.0, 30.0)) -> None:
        self.dot = dot
        self.calls = 0

    def locate(self, frame: Frame) -> MarkerFix:
        self.calls += 1
        return MarkerFix(
            px=self.dot[0],
            py=self.dot[1],
            area=20,
            bbox=(0, 0, 4, 4),
            confidence=0.9,
            source="fake",
            content=BOX,
        )


def _frame(array2d: np.ndarray) -> Frame:
    stacked = np.stack([array2d] * 3, axis=-1)
    return Frame(data=np.ascontiguousarray(stacked, dtype=np.uint8), source="test", captured_at=0.0)


def _pair(dx_bg: int, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """造一对「背景平移」帧；dx_bg<0 表示背景左移（角色向右走）。"""
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (size + 100, size + 100), dtype=np.uint8)
    origin = 50
    f0 = base[origin : origin + size, origin : origin + size]
    f1 = base[origin : origin + size, origin - dx_bg : origin - dx_bg + size]
    return f0, f1


def _black() -> np.ndarray:
    return np.zeros((SIZE, SIZE), dtype=np.uint8)


def _build(dot=(30.0, 30.0), clock=None, **kwargs):
    clock = _Clock() if clock is None else clock
    locator = _FakeLocator(dot)
    return ScrollAwareLocator(locator, clock=clock, **kwargs), locator, clock


# ---------- 参数与默认值 ----------


def test_defaults_match_task_spec() -> None:
    assert DEFAULT_LOW_SCORE == pytest.approx(0.7)
    assert 1.5 <= DEFAULT_PAUSE_AFTER_S <= 2.0


def test_rejects_bad_locator_and_params() -> None:
    with pytest.raises(ScrollLocatorError):
        ScrollAwareLocator(object())  # 没有 locate
    with pytest.raises(ScrollLocatorError):
        ScrollAwareLocator(_FakeLocator(), low_score=1.5)
    with pytest.raises(ScrollLocatorError):
        ScrollAwareLocator(_FakeLocator(), pause_after_s=0.0)


def test_rejects_wrong_compensator_type() -> None:
    with pytest.raises(ScrollLocatorError):
        ScrollAwareLocator(_FakeLocator(), compensator=object())  # type: ignore[arg-type]


# ---------- 正常解算与透传 ----------


def test_accepted_frame_reports_real_dx_and_carries_source() -> None:
    adapter, locator, clock = _build(dot=(30.0, 30.0))
    f0, f1 = _pair(-5)  # 背景左移 5 -> 角色向右

    base = adapter.locate(_frame(f0))
    assert base.accepted is False and base.reason == "baseline"

    locator.dot = (33.0, 30.0)  # 黄点右移 3
    clock.advance(0.1)
    sample = adapter.locate(_frame(f1))

    assert sample.accepted is True
    assert sample.bg_dx == pytest.approx(-5.0)
    assert sample.dot_dx == pytest.approx(3.0)
    assert sample.real_dx == pytest.approx(8.0)
    assert sample.confidence == pytest.approx(0.9)
    assert sample.source.startswith("scroll_aware")


def test_stuck_is_pure_passthrough_without_pause() -> None:
    """视觉静止（stuck=True）只是透传信号，绝不触发停顿/脱困。"""
    adapter, _locator, clock = _build()
    f0, _ = _pair(0)
    adapter.locate(_frame(f0))
    clock.advance(0.1)
    still = adapter.locate(_frame(f0.copy()))  # 完全不动

    assert still.accepted is True
    assert still.stuck is True
    assert still.safe_pause is False  # 关键：stuck 不驱动停顿


def test_rejected_frame_zeroes_real_dx() -> None:
    """单帧 accepted=False：real_dx 归零，下游据此跳过累加。"""
    adapter, _locator, clock = _build()
    f0, _ = _pair(-3)
    adapter.locate(_frame(f0))
    clock.advance(0.05)
    bad = adapter.locate(_frame(_black()))

    assert bad.accepted is False
    assert bad.reason == "low_score"
    assert bad.real_dx == 0.0


# ---------- 安全停顿时间窗 ----------


def test_single_low_frame_does_not_trigger_pause() -> None:
    adapter, _locator, clock = _build()
    f0, _ = _pair(-3)
    adapter.locate(_frame(f0))
    clock.advance(0.05)
    adapter.locate(_frame(_black()))
    # 只低了一帧（0.05s），远不到 1.5~2s。
    assert adapter.paused is False


def test_continuous_low_after_window_triggers_pause_and_resets_baseline() -> None:
    adapter, _locator, clock = _build()
    f0, f1 = _pair(-5)
    adapter.locate(_frame(f0))
    clock.advance(0.1)
    ok = adapter.locate(_frame(f1))
    assert ok.accepted is True
    assert adapter.offset[0] == pytest.approx(-5.0)

    clock.advance(0.4)
    assert adapter.locate(_frame(_black())).safe_pause is False
    clock.advance(0.9)  # 距上次 good 已 1.3s，仍不够
    assert adapter.locate(_frame(_black())).safe_pause is False
    clock.advance(0.9)  # 距上次 good 已 2.2s > 1.75 -> 触发
    paused = adapter.locate(_frame(_black()))

    assert paused.safe_pause is True
    assert adapter.paused is True
    # 停顿瞬间刷新基线：累计偏移清零。
    assert adapter.offset == (0.0, 0.0)


def test_recovery_after_pause_clears_pause() -> None:
    adapter, _locator, clock = _build()
    f0, _ = _pair(-5)
    adapter.locate(_frame(f0))
    clock.advance(0.1)
    adapter.locate(_frame(_pair(-5)[1]))
    # 拉到触发停顿
    clock.advance(2.0)
    assert adapter.locate(_frame(_black())).safe_pause is True

    # 恢复：reset 后首帧成为新基线，第二帧匹配即解除停顿。
    a0, a1 = _pair(-4, size=SIZE)
    assert adapter.locate(_frame(a0)).safe_pause is True  # baseline，仍停顿
    clock.advance(0.1)
    recovered = adapter.locate(_frame(a1))
    assert recovered.accepted is True
    assert recovered.safe_pause is False
    assert adapter.paused is False


def test_reset_clears_state() -> None:
    adapter, _locator, clock = _build()
    f0, f1 = _pair(-5)
    adapter.locate(_frame(f0))
    clock.advance(0.1)
    adapter.locate(_frame(f1))
    assert adapter.offset[0] != 0.0

    adapter.reset()
    assert adapter.offset == (0.0, 0.0)
    assert adapter.paused is False


# ---------- 异常契约（与 locator 一致） ----------


def test_locator_failure_propagates() -> None:
    class _Boom:
        def locate(self, frame: Frame) -> MarkerFix:
            raise SelfMarkerNotFound("no marker")

    adapter = ScrollAwareLocator(_Boom())
    with pytest.raises(SelfMarkerNotFound):
        adapter.locate(_frame(_pair(0)[0]))
