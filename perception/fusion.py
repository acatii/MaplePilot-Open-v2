"""perception/fusion.py：按 confidence 融合多源 Detection，低置信不进入决策。

融合规则（阶段 3）：
1. confidence 为 None 或低于阈值的结果直接丢弃（硬约束 5）；
2. 同一标签的候选按 IoU 做非极大值抑制，保留置信度最高者；
3. 输出按 confidence 降序排列，source 标记为 fusion 并保留原始来源链。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final

from perception.detector import BoundingBox, Detection

LOGGER = logging.getLogger(__name__)

DETECTION_SOURCE_FUSION: Final[str] = "fusion"

DEFAULT_MIN_CONFIDENCE: Final[float] = 0.5
DEFAULT_IOU_THRESHOLD: Final[float] = 0.45


class FusionError(RuntimeError):
    """融合参数或输入非法。"""


def iou(first: BoundingBox, second: BoundingBox) -> float:
    """两个包围盒的交并比。"""
    left = max(first.left, second.left)
    top = max(first.top, second.top)
    right = min(first.right, second.right)
    bottom = min(first.bottom, second.bottom)
    if right <= left or bottom <= top:
        return 0.0
    inter = (right - left) * (bottom - top)
    union = first.area + second.area - inter
    return 0.0 if union <= 0 else float(inter) / float(union)


@dataclass(frozen=True)
class FusionConfig:
    """融合参数。"""

    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    iou_threshold: float = DEFAULT_IOU_THRESHOLD

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise FusionError(f"min_confidence 必须落在 [0, 1]：{self.min_confidence}")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise FusionError(f"iou_threshold 必须落在 [0, 1]：{self.iou_threshold}")


@dataclass
class FusionStats:
    """融合统计，便于审计「丢弃了多少低置信结果」。"""

    received: int = 0
    dropped_low_confidence: int = 0
    dropped_missing_confidence: int = 0
    dropped_suppressed: int = 0
    kept: int = 0
    sources: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "received": self.received,
            "dropped_low_confidence": self.dropped_low_confidence,
            "dropped_missing_confidence": self.dropped_missing_confidence,
            "dropped_suppressed": self.dropped_suppressed,
            "kept": self.kept,
            "sources": dict(self.sources),
        }


class Fusion:
    """多源检测结果融合器。"""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self._config = config or FusionConfig()
        self._stats = FusionStats()

    @property
    def config(self) -> FusionConfig:
        return self._config

    @property
    def stats(self) -> FusionStats:
        return self._stats

    def reset_stats(self) -> None:
        self._stats = FusionStats()

    def fuse(self, detections: Iterable[Detection]) -> list[Detection]:
        """过滤低置信 + 同标签 NMS，返回按置信度降序的结果。"""
        stats = FusionStats()
        candidates: list[Detection] = []
        for detection in detections:
            stats.received += 1
            stats.sources[detection.source] = stats.sources.get(detection.source, 0) + 1
            if detection.confidence is None:
                stats.dropped_missing_confidence += 1
                LOGGER.debug("丢弃无置信度结果：%s", detection.label)
                continue
            if detection.confidence < self._config.min_confidence:
                stats.dropped_low_confidence += 1
                LOGGER.debug(
                    "丢弃低置信结果：%s confidence=%.3f < %.3f",
                    detection.label,
                    detection.confidence,
                    self._config.min_confidence,
                )
                continue
            candidates.append(detection)
        candidates.sort(key=lambda item: float(item.confidence or 0.0), reverse=True)
        kept: list[Detection] = []
        for candidate in candidates:
            suppressed = False
            for existing in kept:
                if existing.label != candidate.label:
                    continue
                if iou(existing.bbox, candidate.bbox) > self._config.iou_threshold:
                    suppressed = True
                    break
            if suppressed:
                stats.dropped_suppressed += 1
                continue
            kept.append(candidate)
        stats.kept = len(kept)
        self._stats = stats
        return [
            Detection(
                bbox=detection.bbox,
                label=detection.label,
                confidence=detection.confidence,
                source=f"{DETECTION_SOURCE_FUSION}:{detection.source}",
            )
            for detection in kept
        ]

    def fuse_many(self, batches: Sequence[Iterable[Detection]]) -> list[Detection]:
        """合并多个来源后统一融合。"""
        merged: list[Detection] = []
        for batch in batches:
            merged.extend(batch)
        return self.fuse(merged)
