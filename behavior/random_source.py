"""统一随机源：behavior 层唯一的随机数入口（硬约束 4）。

除本文件外，全项目不得直接 import random 或调用 random 模块的全局函数；
所有随机性必须经由可注入种子的 RandomSource，以便固定种子复现与调试时关闭随机。

enabled=False 时退化为确定性模式：不产生任何随机波动，用于验收门
「关闭随机时 humanizer 退化为直线 / 固定间隔」。
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


class RandomSource:
    """可注入种子的随机源（包装独立的 random.Random 实例，不用全局状态）。"""

    def __init__(self, seed: int | None = None, *, enabled: bool = True) -> None:
        self._seed = seed
        self._enabled = enabled
        self._rng = random.Random(seed)

    @property
    def seed(self) -> int | None:
        """构造或 reseed 时注入的种子。"""
        return self._seed

    @property
    def enabled(self) -> bool:
        """是否启用随机波动。"""
        return self._enabled

    def reseed(self, seed: int | None) -> None:
        """重新注入种子，序列从头开始。"""
        self._seed = seed
        self._rng = random.Random(seed)

    def uniform(self, low: float, high: float) -> float:
        """[low, high] 上的均匀分布；关闭随机时返回中点。"""
        if low > high:
            raise ValueError(f"uniform 区间非法：low={low}, high={high}")
        if not self._enabled:
            return (low + high) / 2.0
        return self._rng.uniform(low, high)

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """正态分布；关闭随机时返回均值 mu。"""
        if sigma < 0:
            raise ValueError(f"sigma 必须非负：{sigma}")
        if not self._enabled:
            return mu
        return self._rng.gauss(mu, sigma)

    def lognormal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """对数正态分布（中位数 exp(mu)）；关闭随机时返回 exp(mu)。"""
        if sigma < 0:
            raise ValueError(f"sigma 必须非负：{sigma}")
        if not self._enabled:
            return math.exp(mu)
        return self._rng.lognormvariate(mu, sigma)

    def randint(self, low: int, high: int) -> int:
        """[low, high] 上的整数均匀分布；关闭随机时返回中点。"""
        if low > high:
            raise ValueError(f"randint 区间非法：low={low}, high={high}")
        if not self._enabled:
            return (low + high) // 2
        return self._rng.randint(low, high)

    def chance(self, probability: float) -> bool:
        """以 probability 概率返回 True；关闭随机时恒为 False。"""
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"概率必须落在 [0, 1]：{probability}")
        if not self._enabled:
            return False
        return self._rng.random() < probability

    def choice(self, items: Sequence[T]) -> T:
        """从非空序列中选一个；关闭随机时返回中间元素。"""
        if not items:
            raise ValueError("choice 的候选序列为空")
        if not self._enabled:
            return items[len(items) // 2]
        return self._rng.choice(items)
