"""爬绳状态锁存：防止"抓住绳子又掉下来"的反复失锁。

问题
====

YOUR_CLIENT_TITLE 里爬绳是**有状态**的：角色必须先在绳子附近按 Up/Down 抓住绳子，
抓住之后才响应上下移动。而视觉上"抓住了"和"没抓住"极难区分：

- 抓绳瞬间角色位置几乎不变；
- 爬升时角色只在垂直方向移动几像素；
- 松手后角色会掉落，但掉落的头几帧和"正在爬"看起来一样。

如果每帧都重新判断"我抓住绳子了吗"，就会在临界点上反复横跳：
抓 -> 判定没抓住 -> 松手重抓 -> 又判定没抓住 -> …… 角色卡在绳子底部。

解法：双阈值滞回（hysteresis）
=============================

这是 `maplebot-limkoaniun` 的做法（`bot.py:249-258` `_update_ladder`）：

    if self.on_ladder:
        if dx > 3:            # 退出阈值：横向偏出 3px 才认为脱离了
            self.on_ladder = False
    elif dx < 3 and dy != 0:  # 进入阈值：横向贴住且纵向有变化
        self.on_ladder = True

**进入条件和退出条件不对称**，这就是滞回：状态一旦建立就不轻易推翻。
本项目直接采用这个思路，并补上两项它没有的东西：

1. **超时释放**：长时间没有任何纵向移动，说明卡住了，主动释放并重试；
2. **爬升方向记录**：记住本次爬绳是上行还是下行，避免中途反向抖动。

为什么不是"检测到绳子像素就爬"
=============================

纯视觉检测绳子的成本高且不稳（绳子细、颜色接近背景、会被角色遮挡）。
而"抓住后纵向移动"是一个**行为层信号**，比像素判据鲁棒得多。
AI3 的 `maplestory-opencv-automation` 走的是"录制 rope 航点"路线
（`OperationLogger.py:302` `_rope_point`），需要人工标注；
本项目用行为信号自动判定，不需要标注。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from spatial.coordinate import Coordinate

#: 进入爬绳状态的横向阈值（地图像素）。
#:
#: 来自 `maplebot-limkoaniun` `bot.py:257` 的 `dx < 3`。
DEFAULT_ENTER_DX: Final[float] = 3.0

#: 退出爬绳状态的横向阈值（地图像素）。
#:
#: 来自 `bot.py:255` 的 `dx > 3`。
#: **注意**：退出阈值必须 >= 进入阈值，否则会出现"进入即退出"的抖动。
DEFAULT_EXIT_DX: Final[float] = 5.0

#: 判定"有纵向移动"的最小位移（地图像素）。
#:
#: 太小会把噪声当移动，太大会漏掉慢速爬升。1px 是保守值。
DEFAULT_MIN_DY: Final[float] = 1.0

#: 无纵向移动多久后判定卡住（秒）。
DEFAULT_STUCK_TIMEOUT: Final[float] = 2.0


class ClimbDirection(StrEnum):
    """爬绳方向。"""

    UP = "up"
    DOWN = "down"
    NONE = "none"


class RopeError(RuntimeError):
    """爬绳状态机错误。"""


@dataclass(slots=True)
class ClimbState:
    """爬绳状态快照（用于日志与诊断）。"""

    on_rope: bool
    direction: ClimbDirection
    dx: float
    dy: float
    idle_seconds: float
    grabs: int
    drops: int

    def describe(self) -> str:
        """人类可读描述。"""
        where = "绳上" if self.on_rope else "地面"
        return (
            f"{where} 方向={self.direction.value} dx={self.dx:.1f} dy={self.dy:.1f} "
            f"静止={self.idle_seconds:.1f}s 抓取={self.grabs} 脱离={self.drops}"
        )


@dataclass(slots=True)
class RopeLatch:
    """爬绳状态锁存器。

    典型用法：

        latch = RopeLatch()
        latch.observe(current_position)      # 每帧喂入当前位置
        if latch.should_grab:
            key_state.sync({"up"})           # 按 Up 抓绳
        if latch.on_rope:
            key_state.sync({"up" if latch.direction is UP else "down"})
    """

    enter_dx: float = DEFAULT_ENTER_DX
    exit_dx: float = DEFAULT_EXIT_DX
    min_dy: float = DEFAULT_MIN_DY
    stuck_timeout: float = DEFAULT_STUCK_TIMEOUT

    _on_rope: bool = field(default=False, repr=False)
    _direction: ClimbDirection = field(default=ClimbDirection.NONE, repr=False)
    _idle: float = field(default=0.0, repr=False)
    _grabs: int = field(default=0, repr=False)
    _drops: int = field(default=0, repr=False)
    _last: Coordinate | None = field(default=None, repr=False)
    _anchor: Coordinate | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.enter_dx) or self.enter_dx < 0:
            raise RopeError(f"enter_dx 不能为负：{self.enter_dx!r}")
        if not math.isfinite(self.exit_dx) or self.exit_dx < 0:
            raise RopeError(f"exit_dx 不能为负：{self.exit_dx!r}")
        # 滞回的本质是"退出比进入更难"。阈值反了会让状态疯狂抖动。
        if self.exit_dx < self.enter_dx:
            raise RopeError(
                f"exit_dx({self.exit_dx}) 必须 >= enter_dx({self.enter_dx})，"
                "否则状态会在临界点上反复横跳"
            )
        if not math.isfinite(self.min_dy) or self.min_dy < 0:
            raise RopeError(f"min_dy 不能为负：{self.min_dy!r}")
        if not math.isfinite(self.stuck_timeout) or self.stuck_timeout <= 0:
            raise RopeError(f"stuck_timeout 必须是正有限数：{self.stuck_timeout!r}")

    # ------------------------------------------------------------ 查询

    @property
    def on_rope(self) -> bool:
        """当前是否处于"已抓住绳子"状态。"""
        return self._on_rope

    @property
    def direction(self) -> ClimbDirection:
        """当前爬绳方向（未在绳上时为 NONE）。"""
        return self._direction

    @property
    def should_grab(self) -> bool:
        """是否应该尝试抓绳（还没抓住，且需要垂直移动）。

        这里只表达"想抓"，具体抓哪根绳子由上层决定——
        本模块**不做视觉定位**，只维护状态。
        """
        return not self._on_rope and self._direction is not ClimbDirection.NONE

    @property
    def stuck(self) -> bool:
        """是否卡住（在绳上但长时间没有纵向移动）。"""
        return self._on_rope and self._idle >= self.stuck_timeout

    def state(self) -> ClimbState:
        """取状态快照。"""
        dx = dy = 0.0
        if self._last is not None and self._anchor is not None:
            dx = abs(self._last.x - self._anchor.x)
            dy = abs(self._last.y - self._anchor.y)
        return ClimbState(
            on_rope=self._on_rope,
            direction=self._direction,
            dx=dx,
            dy=dy,
            idle_seconds=self._idle,
            grabs=self._grabs,
            drops=self._drops,
        )

    # ------------------------------------------------------------ 状态更新

    def observe(
        self, current: Coordinate, *, delta_seconds: float = 0.0
    ) -> bool:
        """喂入当前位置，更新锁存状态。返回状态是否发生变化。

        这是本模块的**唯一入口**：外部每帧调用一次即可，
        不需要自己去判断"抓住没有"。
        """
        if not isinstance(current, Coordinate):
            raise RopeError(f"current 必须是 Coordinate，实际：{type(current).__name__}")
        if not current.is_map:
            raise RopeError(f"current 必须是 map 坐标，实际：{current.system}")
        if delta_seconds < 0:
            raise RopeError(f"delta_seconds 不能为负：{delta_seconds!r}")

        previous_on_rope = self._on_rope
        previous_direction = self._direction

        if self._anchor is None:
            # 第一帧只建立基准，不做判定——没有基准就没有 dx/dy。
            self._anchor = current
            self._last = current
            return False

        dx = abs(current.x - self._anchor.x)
        dy = current.y - self._anchor.y

        if self._on_rope:
            self._update_on_rope(current, dx, dy, delta_seconds)
        else:
            self._update_on_ground(current, dx, dy)

        self._last = current
        return (
            previous_on_rope != self._on_rope or previous_direction != self._direction
        )

    def _update_on_rope(
        self, current: Coordinate, dx: float, dy: float, delta_seconds: float
    ) -> None:
        """已在绳上：只判断"是否脱离"和"是否卡住"。"""
        # 退出判定用**更宽**的阈值（滞回）。
        if dx > self.exit_dx:
            self._on_rope = False
            self._direction = ClimbDirection.NONE
            self._drops += 1
            self._anchor = current
            self._idle = 0.0
            return

        if abs(dy) >= self.min_dy:
            # 有纵向移动 = 确实在爬。更新锚点并重置静止计时。
            self._direction = (
                ClimbDirection.UP if dy < 0 else ClimbDirection.DOWN
            )
            self._anchor = current
            self._idle = 0.0
        else:
            self._idle += delta_seconds

    def _update_on_ground(self, current: Coordinate, dx: float, dy: float) -> None:
        """在地面：判断是否已经"抓住"。

        进入条件（对齐 `bot.py:257`）：横向贴住锚点 **且** 有纵向移动。
        单纯横向贴住不算——站在绳子旁边不动不该被判定为在爬绳。
        """
        if dx < self.enter_dx and abs(dy) >= self.min_dy:
            self._on_rope = True
            self._direction = ClimbDirection.UP if dy < 0 else ClimbDirection.DOWN
            self._grabs += 1
            self._anchor = current
            self._idle = 0.0

    # ------------------------------------------------------------ 主动控制

    def set_direction(self, direction: ClimbDirection) -> None:
        """设置期望的爬绳方向（上层决定要上行还是下行时调用）。

        这是**意图**，不是状态：实际是否在爬由 `observe()` 根据位移判定。
        """
        if not isinstance(direction, ClimbDirection):
            raise RopeError(f"direction 必须是 ClimbDirection，实际：{type(direction).__name__}")
        if not self._on_rope:
            self._direction = direction

    def release(self, current: Coordinate | None = None) -> None:
        """主动释放（例如卡住需要重新抓）。"""
        if self._on_rope:
            self._drops += 1
        self._on_rope = False
        self._direction = ClimbDirection.NONE
        self._idle = 0.0
        if current is not None:
            self._anchor = current
            self._last = current

    def reset(self) -> None:
        """完全重置（换图时用）。"""
        self._on_rope = False
        self._direction = ClimbDirection.NONE
        self._idle = 0.0
        self._last = None
        self._anchor = None


__all__ = [
    "DEFAULT_ENTER_DX",
    "DEFAULT_EXIT_DX",
    "DEFAULT_MIN_DY",
    "DEFAULT_STUCK_TIMEOUT",
    "ClimbDirection",
    "ClimbState",
    "RopeError",
    "RopeLatch",
]
