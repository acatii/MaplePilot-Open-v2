"""按键死锁看门狗：超时未松开的键强制释放（P0-2）。

为什么需要看门狗
================

按键是**有状态的物理资源**。程序崩了、逻辑分支漏了、异常被吞了、kill switch
在半途触发——键就永久按在那里。此时角色会朝一个方向一直走，
连续挂机 2 小时的底线直接失守。

AI3 的事故记录（`ANALYSIS_INPUT_AI3.md`）
------------------------------------------
- `MapleStoryAutoLevelUp-CN`：`方向键会一直保持按下…等前台切回来角色已经在
  往一个方向暴走`。
- `maplestory-opencv-automation`：`self._key_up(self.up_key)  # 因為一直沒辦法
  彈起UP，所以直接寫在這裡` —— 卡键后打的硬编码补丁。

6 个同类项目里**只有 maplebot-limkoaniun 有真正的超时看门狗**，
它的做法是给每条指令一个"租约"（lease）：`command_timeout_s = 0.75`，
租约过期就 `release_all()`。

设计取舍
========

**不自己起线程**。由 loop 每轮调用 `check()`。
理由：(1) 后台线程在 pytest 里难以确定性清理；(2) "每轮检查"与既有闭环节奏
天然对齐；(3) limkoaniun 也是 worker tick 里调，不是独立线程。

**超时阈值不能随便配**。默认 `2 × 单次最大按住时长`，且受硬上限
`HARD_MAX_HOLD_SECONDS` 约束——配置只能调小。
阈值太大等于没有看门狗，太小会在正常长按（如爬绳按住上）时误杀。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from input.key_state import KeyStateManager, KeyStateSnapshot

LOGGER = logging.getLogger(__name__)

#: 单个键允许被按住的**硬上限**（秒）。超过此值的配置会被拒绝，不是静默钳制。
#:
#: 依据：闭环里单次按键最长 `MAX_KEY_HOLD_SECONDS = 0.2s`（loop/runner.py），
#: 爬绳/长按场景也不会超过 1 秒。2 秒留足余量，同时保证真卡住时能被发现。
#: 硬上限：单个键允许被按住的最长秒数（看门狗强制断键阈值）。
#:
#: 【2026-11-29 调整：2.0 -> 5.0】
#: 方案 B 改为"持续按住直到预测停车点"，一次直线行走可能按住 2~4 秒
#: （实测走 300 world px 需要 2.56 秒）。旧上限 2.0 会在正常行走中途
#: 强制断键，把顺滑移动打断成"走一下停一下"——正是要修的病。
#:
#: 但**不能无限放宽**：这仍是硬边界，配置只能调小。
#: 5.0 秒的依据：满速 128.75 world px/s x 5s = 643 world px，
#: 超过任何单次直线行走需求；同时远小于"暴走造成事故"的时间尺度。
HARD_MAX_HOLD_SECONDS: Final[float] = 5.0

#: 默认超时倍数：阈值 = 倍数 × 单次最大按住时长。
#:
#: 2 倍的理由：正常按键有"按下 → 等待 → 释放"的抖动，1 倍会在边界误杀；
#: 2 倍既不会误杀，又能在真卡住后约 0.4 秒内发现。
DEFAULT_TIMEOUT_FACTOR: Final[float] = 2.0

#: 默认的单次最大按住时长（与 loop/runner.py 的 MAX_KEY_HOLD_SECONDS 一致）。
DEFAULT_MAX_HOLD_SECONDS: Final[float] = 0.2


class WatchdogError(RuntimeError):
    """看门狗配置或使用方式非法。"""


@dataclass(frozen=True, slots=True)
class WatchdogConfig:
    """看门狗参数。所有值都受硬上限约束，只能收紧不能放宽。"""

    #: 单个键允许被按住的最长秒数。
    timeout_seconds: float = DEFAULT_TIMEOUT_FACTOR * DEFAULT_MAX_HOLD_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.timeout_seconds, bool) or not isinstance(
            self.timeout_seconds, (int, float)
        ):
            raise WatchdogError(
                f"timeout_seconds 必须是数值，实际：{self.timeout_seconds!r}"
            )
        value = float(self.timeout_seconds)
        if value <= 0:
            raise WatchdogError(f"timeout_seconds 必须为正，实际：{value}")
        if value > HARD_MAX_HOLD_SECONDS:
            # 关键防呆：越界报错而不是静默钳制——与 core 配置体系的原则一致。
            raise WatchdogError(
                f"timeout_seconds = {value} 超过硬上限 {HARD_MAX_HOLD_SECONDS}；"
                "看门狗阈值只能收紧，不能放宽（放太宽等于没有看门狗）"
            )

    @classmethod
    def from_max_hold(
        cls, max_hold_seconds: float, *, factor: float = DEFAULT_TIMEOUT_FACTOR
    ) -> WatchdogConfig:
        """按"单次最大按住时长 × 倍数"构造，并自动夹到硬上限以内。

        这是**构造**阶段的夹紧（用户没直接指定阈值），与 `__post_init__`
        的"越界报错"不冲突：后者防的是有人手写一个过大的绝对值。
        """
        if factor <= 0:
            raise WatchdogError(f"factor 必须为正，实际：{factor}")
        timeout = min(float(max_hold_seconds) * float(factor), HARD_MAX_HOLD_SECONDS)
        return cls(timeout_seconds=max(timeout, 0.01))


@dataclass(frozen=True, slots=True)
class StuckKey:
    """一个超时未松开的键。"""

    semantic: str
    physical_key: str
    held_seconds: float

    def __str__(self) -> str:
        return f"{self.semantic}（{self.physical_key}）已按住 {self.held_seconds:.3f}s"


@dataclass(frozen=True, slots=True)
class WatchdogReport:
    """一次检查的结果。"""

    #: 本次被强制释放的键。
    released: tuple[StuckKey, ...] = ()
    #: 检查时的完整状态快照（审计用）。
    snapshot: KeyStateSnapshot | None = None

    @property
    def triggered(self) -> bool:
        """本次检查是否触发了强制释放。"""
        return bool(self.released)

    def describe(self) -> str:
        """人类可读的描述，供日志与审计使用。"""
        if not self.released:
            return "无卡键"
        return "强制释放卡键：" + "；".join(str(item) for item in self.released)


class KeyWatchdog:
    """按键死锁看门狗。

    用法
    ----
    ```python
    watchdog = KeyWatchdog(manager, config=WatchdogConfig())
    manager.sync(["left"])
    ...
    report = watchdog.check()   # 每轮循环调用一次
    if report.triggered:
        logger.warning(report.describe())
    ```

    时间源可注入（`clock`），测试里传假时钟即可确定性地验证超时。
    """

    def __init__(
        self,
        manager: KeyStateManager,
        *,
        config: WatchdogConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(manager, KeyStateManager):
            raise WatchdogError(
                f"manager 必须是 KeyStateManager，实际：{type(manager).__name__}"
            )
        self._manager = manager
        self._config = WatchdogConfig() if config is None else config
        if clock is None:
            import time as _time

            clock = _time.monotonic
        if not callable(clock):
            raise WatchdogError(f"clock 必须可调用，实际：{type(clock).__name__}")
        self._clock = clock
        #: 语义键名 -> 按下时刻。在 sync 前后由 `track` 维护。
        self._press_times: dict[str, float] = {}
        self._last_snapshot = manager.snapshot()

    @property
    def config(self) -> WatchdogConfig:
        """当前生效的看门狗参数。"""
        return self._config

    @property
    def manager(self) -> KeyStateManager:
        """受管辖的按键状态管理器。"""
        return self._manager

    def observe(self) -> KeyStateSnapshot:
        """观察当前状态并更新按下时刻表（每次 sync 之后调用）。

        为什么需要单独一步：`KeyStateManager` 不知道"什么时候按下的"，
        它只管"现在按着什么"。时间信息由看门狗自己维护，
        这样管理器可以保持纯粹的同步逻辑，不必掺入时钟。
        """
        snapshot = self._manager.snapshot()
        now = self._clock()
        previously = set(self._last_snapshot.pressed_semantic)
        currently = set(snapshot.pressed_semantic)

        for semantic in currently - previously:
            self._press_times[semantic] = now
        for semantic in previously - currently:
            self._press_times.pop(semantic, None)
        # 状态里已经不存在的键，时刻表也要清掉，否则会越积越多
        for semantic in list(self._press_times):
            if semantic not in currently:
                self._press_times.pop(semantic, None)

        self._last_snapshot = snapshot
        return snapshot

    def check(self) -> WatchdogReport:
        """检查是否有键超时未松开；有则强制释放。

        每次循环调用一次。返回的报告可直接写进审计日志。
        """
        snapshot = self.observe()
        now = self._clock()
        timeout = self._config.timeout_seconds

        stuck: list[StuckKey] = []
        for semantic, pressed_at in sorted(self._press_times.items()):
            held = now - pressed_at
            if held < timeout:
                continue
            physical = self._manager.resolve_key(semantic)
            stuck.append(
                StuckKey(semantic=semantic, physical_key=physical, held_seconds=held)
            )

        if not stuck:
            return WatchdogReport(released=(), snapshot=snapshot)

        # 只释放超时的键，不动其他键：其他键可能正处于正常的按住周期内。
        stuck_names = {item.semantic for item in stuck}
        self._manager.sync(set(snapshot.pressed_semantic) - stuck_names)
        for semantic in stuck_names:
            self._press_times.pop(semantic, None)

        report = WatchdogReport(released=tuple(stuck), snapshot=self._manager.snapshot())
        LOGGER.warning("看门狗触发：%s", report.describe())
        return report

    def reset(self) -> None:
        """清空按下时刻表（例如 kill switch 之后重新开始）。"""
        self._press_times.clear()
        self._last_snapshot = self._manager.snapshot()
