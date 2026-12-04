"""动态怪物识别接口（YOLO 空壳）。

V4 架构定调：**OpenCV 只负责静态 UI**（小地图 / 血条 / 伤害数字），
动态怪物识别一律走 YOLO，严禁再用 OpenCV 硬磕怪物。

MVP 阶段只留接口：``YoloDetector.detect()`` 默认返回空列表，
主循环接上它不会报错；接入真实权重时只需替换本类的 ``_infer``。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: 检测结果来源标识。
DETECTION_SOURCE_YOLO: str = "yolo"

#: 默认的批量结果保鲜期（秒）。2B 切异步线程后，过期结果不得驱动输入。
DEFAULT_MAX_AGE_SECONDS: float = 0.3


@dataclass(frozen=True, slots=True)
class Target:
    """一个怪物目标框（像素坐标，左上/右下）。"""

    x1: float
    y1: float
    x2: float
    y2: float
    #: 类别 ID（由模型类别表决定）。
    cls_id: int
    #: 置信度（0~1）。
    conf: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"目标框坐标不合法：{self}")
        if not 0.0 <= float(self.conf) <= 1.0:
            raise ValueError(f"置信度必须落在 [0,1]：{self.conf}")

    @property
    def width(self) -> float:
        """框宽（像素）。"""
        return float(self.x2 - self.x1)

    @property
    def height(self) -> float:
        """框高（像素）。"""
        return float(self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        """框中心坐标（用于计算与角色的距离）。"""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True, slots=True)
class DetectionBatch:
    """一帧检测结果的批次封装。

    2B 切异步线程后，下游必须能判断"这份结果是不是已经过期"，避免用旧帧
    的检测框驱动输入。本轮只做容器与时间戳契约，不做 FrameSnapshot。

    ``captured_at`` 用 ``time.monotonic()``（与主循环时钟同源）；
    ``frame_id`` 为可选帧号，默认 None，便于将来关联截图缓冲。
    """

    #: 本帧检出的目标（空元组表示没有目标，而不是"未知"）。
    targets: tuple[Target, ...]
    #: 该帧的采集时间（``time.monotonic()``，秒）。
    captured_at: float
    #: 可选帧号；None 表示调用方未提供。
    frame_id: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.captured_at)):
            raise ValueError(f"captured_at 必须是有限数值：{self.captured_at}")
        if self.frame_id is not None and (
            not isinstance(self.frame_id, int) or isinstance(self.frame_id, bool)
        ):
            raise ValueError(f"frame_id 必须是 int 或 None：{self.frame_id!r}")

    def is_fresh(self, now: float, max_age_s: float = DEFAULT_MAX_AGE_SECONDS) -> bool:
        """这份结果在 ``now`` 时刻是否仍然新鲜。

        边界语义：年龄恰好等于 ``max_age_s`` 视为新鲜（闭区间），
        超过则过期；``now`` 早于 ``captured_at``（时钟回拨/参数写错）
        一律视为不新鲜，绝不拿未来时间戳的数据驱动输入。
        """
        if not math.isfinite(float(now)):
            return False
        age_s = float(now) - float(self.captured_at)
        if age_s < 0.0:
            return False
        # 浮点减法会有 ulp 级误差（10.3 - 10.0 = 0.3000000000000007），
        # 这里给 1ns 容差，保证"恰好 300ms"仍判新鲜。
        return age_s <= float(max_age_s) + 1e-9


class YoloDetector:
    """YOLO 怪物检测器（空壳实现）。

    默认 ``available=False``、``detect()`` 返回空列表：
    这是**故意的**——没有权重时宁可「看不见怪」也不要乱框，
    上层据此跳过攻击，绝不会对空气放技能。
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._model_path = None if model_path is None else Path(model_path)

    @property
    def model_path(self) -> Path | None:
        """权重路径；None 表示尚未配置。"""
        return self._model_path

    @property
    def available(self) -> bool:
        """是否可真正推理。空壳恒为 False。"""
        return False

    def detect(self, frame: Any) -> list[Target]:
        """识别一帧里的怪物。空壳永远返回空列表。"""
        return self._infer(frame)

    def detect_batch(
        self, frame: Any, *, captured_at: float | None = None
    ) -> DetectionBatch:
        """识别一帧并封装成带时间戳的 :class:`DetectionBatch`。

        ``captured_at`` 缺省时取当前 ``time.monotonic()``；由调用方在抓帧
        那一刻传入更准确（尤其 2B 异步线程里，推理耗时不应当作采集时间）。
        """
        stamp = time.monotonic() if captured_at is None else float(captured_at)
        return DetectionBatch(targets=tuple(self.detect(frame)), captured_at=stamp)

    def _infer(self, frame: Any) -> list[Target]:
        """真正的推理入口：接入权重时重写本方法。"""
        del frame
        return []
