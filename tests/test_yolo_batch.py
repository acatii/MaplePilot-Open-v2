"""YOLO 批次时间戳契约（2A-3）。

只验证容器与新鲜度判定，不做真实推理：``YoloDetector`` 仍是空壳，
``detect_batch`` 默认返回空 targets。
"""

from __future__ import annotations

import math
import time

import pytest

from perception.yolo import DetectionBatch, Target, YoloDetector


def _target() -> Target:
    return Target(x1=0, y1=0, x2=10, y2=10, cls_id=1, conf=0.9)


def test_is_fresh_boundaries() -> None:
    """0ms / 300ms 新鲜，301ms 过期（300ms 闭区间）。"""
    batch = DetectionBatch(targets=(), captured_at=10.0)
    assert batch.is_fresh(10.0) is True
    assert batch.is_fresh(10.3) is True
    assert batch.is_fresh(10.301) is False


def test_is_fresh_rejects_future_timestamp() -> None:
    """now 早于采集时间说明时钟异常，不得当成新鲜。"""
    batch = DetectionBatch(targets=(), captured_at=10.0)
    assert batch.is_fresh(9.999) is False


def test_frame_id_defaults_to_none_and_passes_through() -> None:
    assert DetectionBatch(targets=(), captured_at=0.0).frame_id is None
    assert DetectionBatch(targets=(), captured_at=0.0, frame_id=42).frame_id == 42


def test_frame_id_rejects_non_int() -> None:
    with pytest.raises(ValueError):
        DetectionBatch(targets=(), captured_at=0.0, frame_id=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DetectionBatch(targets=(), captured_at=0.0, frame_id=1.5)  # type: ignore[arg-type]


def test_captured_at_must_be_finite() -> None:
    with pytest.raises(ValueError):
        DetectionBatch(targets=(), captured_at=math.nan)


def test_detect_batch_defaults_to_empty_and_now() -> None:
    detector = YoloDetector()
    before = time.monotonic()
    batch = detector.detect_batch(object())
    after = time.monotonic()
    assert batch.targets == ()
    assert before <= batch.captured_at <= after
    assert batch.frame_id is None


def test_detect_batch_passes_explicit_timestamp_and_targets() -> None:
    class _FixedDetector(YoloDetector):
        def detect(self, frame: object) -> list[Target]:
            return [_target()]

    batch = _FixedDetector().detect_batch(object(), captured_at=123.5)
    assert batch.captured_at == 123.5
    assert len(batch.targets) == 1
    assert batch.targets[0].cls_id == 1
