"""拟人化输入层：贝塞尔轨迹 + 按键时长分布 + 微停顿 + 对数正态反应时间。

全部随机性经由 behavior.random_source.RandomSource（硬约束 4）：
同一 seed 下输出逐字节可复现；关闭随机时退化为直线轨迹 / 固定时长。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from .random_source import RandomSource


@dataclass(frozen=True, slots=True)
class Point:
    """轨迹采样点（浮点坐标，由调用方按 viewport 坐标使用）。"""

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BehaviorProfile:
    """拟人化参数档案（可配置、可替换、可 A/B）。"""

    name: str = "default"
    path_points: int = 24
    curvature: float = 0.28
    key_hold_base: float = 0.060
    key_hold_sigma: float = 0.35
    key_interval_base: float = 0.120
    key_interval_sigma: float = 0.30
    reaction_median: float = 0.220
    reaction_sigma: float = 0.35
    micro_pause_probability: float = 0.15
    micro_pause_min: float = 0.020
    micro_pause_max: float = 0.090

    def __post_init__(self) -> None:
        if self.path_points < 1:
            raise ValueError("path_points 至少为 1")
        if not 0.0 <= self.micro_pause_probability <= 1.0:
            raise ValueError("micro_pause_probability 必须落在 [0, 1]")
        if self.micro_pause_min > self.micro_pause_max:
            raise ValueError("micro_pause_min 不得大于 micro_pause_max")


@dataclass(frozen=True, slots=True)
class Keystroke:
    """一次按键的拟人化时序。"""

    key: str
    delay_before: float
    hold_duration: float
    micro_pause: float


def plan_to_bytes(plan: list[Keystroke]) -> bytes:
    """把按键计划序列化为规范化 JSON 字节（用于逐字节复现比对）。"""
    payload = json.dumps([asdict(step) for step in plan], sort_keys=True, separators=(",", ":"))
    return payload.encode("utf-8")


class InputHumanizer:
    """输入拟人化器：轨迹、按键时长、微停顿、反应时间。"""

    def __init__(
        self,
        profile: BehaviorProfile | None = None,
        random_source: RandomSource | None = None,
    ) -> None:
        self._profile = BehaviorProfile() if profile is None else profile
        self._random_source = RandomSource() if random_source is None else random_source

    @property
    def profile(self) -> BehaviorProfile:
        """当前行为档案。"""
        return self._profile

    @property
    def random_source(self) -> RandomSource:
        """当前随机源。"""
        return self._random_source

    def move_path(self, start: Point, end: Point) -> list[Point]:
        """生成 start -> end 的移动轨迹。

        启用随机：三次贝塞尔曲线，控制点沿法线方向随机偏移；
        关闭随机：退化为直线（等间距线性插值）。
        """
        count = self._profile.path_points
        dx = end.x - start.x
        dy = end.y - start.y
        if not self._random_source.enabled:
            return [
                Point(start.x + dx * index / count, start.y + dy * index / count)
                for index in range(count + 1)
            ]

        distance = math.hypot(dx, dy)
        if distance == 0.0:
            return [Point(start.x, start.y)]

        normal_x, normal_y = -dy / distance, dx / distance
        offset_one = self._random_source.uniform(0.05, self._profile.curvature) * distance
        offset_two = self._random_source.uniform(0.05, self._profile.curvature) * distance
        control_one = Point(
            start.x + dx / 3 + normal_x * offset_one,
            start.y + dy / 3 + normal_y * offset_one,
        )
        control_two = Point(
            start.x + 2 * dx / 3 + normal_x * offset_two,
            start.y + 2 * dy / 3 + normal_y * offset_two,
        )
        return [
            self._bezier_point(start, control_one, control_two, end, index / count)
            for index in range(count + 1)
        ]

    @staticmethod
    def _bezier_point(
        start: Point, control_one: Point, control_two: Point, end: Point, t: float
    ) -> Point:
        """三次贝塞尔曲线在参数 t 处的点（保留 3 位小数，保证跨平台字节稳定）。"""
        u = 1.0 - t
        x = (u ** 3) * start.x + 3 * (u ** 2) * t * control_one.x
        x += 3 * u * (t ** 2) * control_two.x + (t ** 3) * end.x
        y = (u ** 3) * start.y + 3 * (u ** 2) * t * control_one.y
        y += 3 * u * (t ** 2) * control_two.y + (t ** 3) * end.y
        return Point(round(x, 3), round(y, 3))

    def reaction_time(self) -> float:
        """对数正态反应时间（中位数 = profile.reaction_median）。"""
        value = self._profile.reaction_median * self._random_source.lognormal(
            0.0, self._profile.reaction_sigma
        )
        return round(value, 4)

    def key_hold_duration(self, key: str) -> float:
        """按键持续时长（对数正态分布；关闭随机时等于基准值）。"""
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"按键名非法：{key!r}")
        value = self._profile.key_hold_base * self._random_source.lognormal(
            0.0, self._profile.key_hold_sigma
        )
        return round(value, 4)

    def key_interval(self) -> float:
        """两次按键之间的间隔（对数正态分布；关闭随机时等于基准值）。"""
        value = self._profile.key_interval_base * self._random_source.lognormal(
            0.0, self._profile.key_interval_sigma
        )
        return round(value, 4)

    def micro_pause(self) -> float:
        """微停顿：按概率插入短停顿；关闭随机时恒为 0.0。"""
        if not self._random_source.chance(self._profile.micro_pause_probability):
            return 0.0
        value = self._random_source.uniform(
            self._profile.micro_pause_min, self._profile.micro_pause_max
        )
        return round(value, 4)

    def keystroke_plan(self, keys: list[str]) -> list[Keystroke]:
        """把一串按键编排为拟人化时序（首键前用反应时间，其余用按键间隔）。"""
        plan: list[Keystroke] = []
        for index, key in enumerate(keys):
            delay = self.reaction_time() if index == 0 else self.key_interval()
            plan.append(
                Keystroke(
                    key=key.strip().lower(),
                    delay_before=delay,
                    hold_duration=self.key_hold_duration(key),
                    micro_pause=self.micro_pause(),
                )
            )
        return plan
