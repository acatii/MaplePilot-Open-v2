"""YOLO 空壳：主循环接上它不报错，且绝不乱框怪物。"""

from __future__ import annotations

import pytest

from perception.yolo import Target, YoloDetector


def test_default_detector_is_unavailable_and_returns_empty() -> None:
    detector = YoloDetector()
    assert detector.available is False
    assert detector.model_path is None
    assert detector.detect(object()) == []


def test_target_geometry() -> None:
    target = Target(x1=0, y1=0, x2=10, y2=20, cls_id=1, conf=0.8)
    assert target.width == 10.0
    assert target.height == 20.0
    assert target.center == (5.0, 10.0)


def test_target_rejects_invalid_box_and_confidence() -> None:
    with pytest.raises(ValueError):
        Target(x1=10, y1=0, x2=0, y2=0, cls_id=0, conf=0.5)
    with pytest.raises(ValueError):
        Target(x1=0, y1=0, x2=1, y2=1, cls_id=0, conf=1.5)
