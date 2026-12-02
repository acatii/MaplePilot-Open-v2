"""动态怪物识别接口（YOLO 空壳）。

V4 架构定调：**OpenCV 只负责静态 UI**（小地图 / 血条 / 伤害数字），
动态怪物识别一律走 YOLO，严禁再用 OpenCV 硬磕怪物。

MVP 阶段只留接口：``YoloDetector.detect()`` 默认返回空列表，
主循环接上它不会报错；接入真实权重时只需替换本类的 ``_infer``。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: 检测结果来源标识。
DETECTION_SOURCE_YOLO: str = "yolo"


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

    def _infer(self, frame: Any) -> list[Target]:
        """真正的推理入口：接入权重时重写本方法。"""
        del frame
        return []
