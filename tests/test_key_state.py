"""KeyStateManager 与 KeyWatchdog 的测试（P0-2）。

覆盖三件事：
1. 轴互斥（按左前先松右）—— 总监明确要求；
2. 幂等差量同步 —— AI3 对比报告「设计一」；
3. 死锁看门狗超时强制释放 —— 总监明确要求，AI3 对比报告「设计三」。

所有测试都用假后端（记录调用序列），不碰真实键鼠。
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from input.backend import InputBackend, InputBackendStoppedError, ScreenBounds
from input.key_state import (
    KeyStateError,
    KeyStateManager,
    KeyStateSnapshot,
)
from safety.watchdog import (
    DEFAULT_TIMEOUT_FACTOR,
    HARD_MAX_HOLD_SECONDS,
    KeyWatchdog,
    WatchdogConfig,
    WatchdogError,
)


class FakeBackend(InputBackend):
    """记录每一次 press/release 调用，便于断言调用序列。"""

    def __init__(self) -> None:
        super().__init__(ScreenBounds(1920, 1080))
        self.calls: list[tuple[str, str]] = []
        self.pressed: set[str] = set()

    def press(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        self.calls.append(("press", normalized))
        self.pressed.add(normalized)

    def release(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        self.calls.append(("release", normalized))
        self.pressed.discard(normalized)

    def move(self, x: int, y: int) -> None:
        self._check_point(x, y)

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._check_point(x, y)

    def stop(self) -> None:
        self._mark_stopped()


class StopFailingBackend(FakeBackend):
    """release 一律抛 InputBackendStoppedError，模拟 kill switch 触发后的状态。"""

    def release(self, key: str) -> None:
        self.calls.append(("release-failed", key.strip().lower()))
        raise InputBackendStoppedError("后端已 stop")


class FakeClock:
    """可手动推进的假时钟，让超时测试完全确定性。"""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def backend() -> FakeBackend:
    return FakeBackend()


#: 语义名 -> 物理键名。注意 `jump` 是语义名，物理键是 `space`
#: （后端只认物理键名，这是硬约束 2 的分层）。
SEMANTIC_KEYMAP = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "jump": "space",
    "attack": "shift",
}


@pytest.fixture()
def manager(backend: FakeBackend) -> KeyStateManager:
    return KeyStateManager(backend, keymap=SEMANTIC_KEYMAP)


# ---------------------------------------------------------------- 基本同步


def test_sync_presses_and_releases(manager: KeyStateManager, backend: FakeBackend) -> None:
    """sync 按下期望键，再 sync 空集合时全部释放。"""
    manager.sync(["left"])
    assert backend.calls == [("press", "left")]
    assert manager.is_pressed("left")

    manager.sync([])
    assert backend.calls == [("press", "left"), ("release", "left")]
    assert not manager.is_pressed("left")


def test_sync_is_idempotent(manager: KeyStateManager, backend: FakeBackend) -> None:
    """重复 sync 同一个集合不得重复按键（幂等）。"""
    manager.sync(["left"])
    manager.sync(["left"])
    manager.sync(["left"])
    assert backend.calls == [("press", "left")], "幂等接口不得重复按键"


def test_sync_only_diffs(manager: KeyStateManager, backend: FakeBackend) -> None:
    """从 {left} 变到 {left, jump} 时，只按 jump，不动 left。"""
    manager.sync(["left"])
    backend.calls.clear()
    manager.sync(["left", "jump"])
    assert backend.calls == [("press", "space")], (
        "已按下的键不应被重新按下；jump 的物理键是 space"
    )


def test_sync_rejects_bare_string(manager: KeyStateManager) -> None:
    """传单个字符串是最常见误用：sync("left") 会被当成 l/e/f/t 四个键。"""
    with pytest.raises(KeyStateError) as exc_info:
        manager.sync("left")  # type: ignore[arg-type]
    assert "sync(['left'])" in str(exc_info.value)


def test_sync_rejects_empty_key(manager: KeyStateManager) -> None:
    """空键名必须报错。"""
    with pytest.raises(KeyStateError):
        manager.sync([""])


# ---------------------------------------------------------------- 轴互斥（核心要求）


def test_opposite_key_released_before_new_direction(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """**核心要求**：按左之前必须先松开右。"""
    manager.sync(["right"])
    backend.calls.clear()

    manager.sync(["left"])

    assert backend.calls == [("release", "right"), ("press", "left")], (
        "切换方向必须先释放反向键，再按下新方向；"
        f"实际调用序列：{backend.calls}"
    )
    assert backend.pressed == {"left"}


def test_opposite_key_not_pressed_simultaneously(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """任何时刻都不得出现左右同时按下。"""
    for want in (["left"], ["right"], ["left"], ["right"]):
        manager.sync(want)
        assert len(backend.pressed) <= 1, (
            f"轴互斥失效：同时按下 {backend.pressed}"
        )


def test_axis_conflict_keeps_one_and_counts(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """同时期望左右时，保留一个、丢弃另一个，并记录冲突次数。"""
    snapshot = manager.sync(["left", "right"])
    assert len(backend.pressed) == 1, "不得同时按下同轴两个键"
    assert snapshot.axis_conflicts == 1, "冲突必须被计数（决策抖动诊断）"


def test_vertical_axis_is_also_exclusive(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """上下轴同样互斥。"""
    manager.sync(["up"])
    manager.sync(["down"])
    assert backend.pressed == {"down"}
    assert ("release", "up") in backend.calls


def test_different_axes_coexist(manager: KeyStateManager, backend: FakeBackend) -> None:
    """不同轴可以同时按下（斜向移动/跳+走）。"""
    manager.sync(["left", "up"])
    assert backend.pressed == {"left", "up"}, "不同轴应能共存"


def test_release_opposite_first_can_be_disabled(backend: FakeBackend) -> None:
    """配置关闭时不再保证顺序（但仍不允许同时按下）。"""
    manager = KeyStateManager(backend, release_opposite_first=False)
    manager.sync(["right"])
    backend.calls.clear()
    manager.sync(["left"])
    # 无论顺序如何，最终状态必须是只有 left
    assert backend.pressed == {"left"}


# ---------------------------------------------------------------- 查询接口


def test_snapshot_is_immutable(manager: KeyStateManager) -> None:
    """快照必须不可变：外部拿不到活引用，就不可能绕过管理器改状态。"""
    manager.sync(["left"])
    snapshot = manager.snapshot()
    assert isinstance(snapshot, KeyStateSnapshot)
    with pytest.raises(FrozenInstanceError):
        snapshot.pressed = frozenset()  # type: ignore[misc]


def test_snapshot_reports_axis_holders(manager: KeyStateManager) -> None:
    """快照要能回答"每个轴现在被谁占着"。"""
    manager.sync(["left", "up"])
    holders = manager.snapshot().axis_holders
    assert holders["horizontal"] == "left"
    assert holders["vertical"] == "up"


def test_snapshot_counts_presses_and_releases(manager: KeyStateManager) -> None:
    """累计计数用于审计与抖动检测。"""
    manager.sync(["left"])
    manager.sync([])
    manager.sync(["right"])
    snapshot = manager.snapshot()
    assert snapshot.total_presses == 2
    assert snapshot.total_releases == 1


def test_release_all_is_idempotent(manager: KeyStateManager, backend: FakeBackend) -> None:
    """release_all 在没有键按下时不得产生调用。"""
    manager.release_all()
    assert backend.calls == []


# ---------------------------------------------------------------- 键位映射


def test_keymap_translates_semantic_to_physical(backend: FakeBackend) -> None:
    """语义名与物理键名分离：换键位不影响轴逻辑。"""
    manager = KeyStateManager(backend, keymap={"left": "a", "right": "d"})
    manager.sync(["left"])
    assert backend.calls == [("press", "a")], "语义名 left 应翻译成物理键 a"
    assert manager.snapshot().pressed == frozenset({"a"})
    assert manager.snapshot().pressed_semantic == frozenset({"left"})


def test_axis_logic_uses_semantic_names(backend: FakeBackend) -> None:
    """轴互斥基于语义名，换键位后仍然生效。"""
    manager = KeyStateManager(backend, keymap={"left": "a", "right": "d"})
    manager.sync(["right"])
    manager.sync(["left"])
    assert ("release", "d") in backend.calls
    assert backend.pressed == {"a"}


# ---------------------------------------------------------------- 释放失败


def test_release_failure_still_clears_state() -> None:
    """释放失败时仍要清掉状态，否则下次 sync 会以为键还按着而跳过释放。"""
    backend = StopFailingBackend()
    manager = KeyStateManager(backend)
    manager.sync(["left"])
    manager.sync([])  # release 抛异常
    assert not manager.is_pressed("left"), (
        "释放失败也必须清状态，否则会变成真正的永久卡键"
    )
# ---------------------------------------------------------------- 看门狗


def test_watchdog_does_not_fire_within_timeout(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """未超时时不得误杀正常按住。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()
    clock.advance(watchdog.config.timeout_seconds * 0.5)
    report = watchdog.check()
    assert not report.triggered, "未超时不得释放"
    assert manager.is_pressed("left")


def test_watchdog_releases_stuck_key(manager: KeyStateManager, backend: FakeBackend) -> None:
    """**核心要求**：超时未松开的键必须被强制释放。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()

    clock.advance(watchdog.config.timeout_seconds + 0.01)
    report = watchdog.check()

    assert report.triggered, "超时必须触发看门狗"
    assert len(report.released) == 1
    assert report.released[0].semantic == "left"
    assert not manager.is_pressed("left"), "卡键必须被真正释放"
    assert backend.pressed == set()


def test_watchdog_report_has_held_seconds(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """报告要带"按了多久"，供审计判断是真卡住还是阈值太紧。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()
    clock.advance(5.0)
    report = watchdog.check()
    assert report.released[0].held_seconds == pytest.approx(5.0)


def test_watchdog_only_releases_stuck_keys(
    manager: KeyStateManager, backend: FakeBackend
) -> None:
    """只释放超时的键，不动仍在正常周期内的键。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()
    clock.advance(1.0)
    manager.sync(["left", "jump"])  # jump 是新按下的
    watchdog.observe()

    # 再推进，让 left 超时但 jump 没超时
    clock.advance(watchdog.config.timeout_seconds)
    report = watchdog.check()

    assert [item.semantic for item in report.released] == ["left"]
    assert manager.is_pressed("jump"), "未超时的键不得被误杀"


def test_watchdog_resets_timer_on_release(manager: KeyStateManager) -> None:
    """释放后时刻表要清掉，否则重新按下会立即被判超时。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()
    manager.sync([])
    watchdog.observe()

    clock.advance(10.0)
    manager.sync(["left"])
    watchdog.observe()
    report = watchdog.check()
    assert not report.triggered, "重新按下的键必须重新计时"


def test_watchdog_report_describe(manager: KeyStateManager) -> None:
    """报告的人类可读描述要包含键名与时长。"""
    clock = FakeClock()
    watchdog = KeyWatchdog(manager, clock=clock)
    manager.sync(["left"])
    watchdog.observe()
    clock.advance(3.0)
    text = watchdog.check().describe()
    assert "left" in text
    assert "3.000s" in text


def test_watchdog_no_stuck_describe() -> None:
    """无卡键时描述固定。"""
    from safety.watchdog import WatchdogReport

    assert WatchdogReport().describe() == "无卡键"


# ---------------------------------------------------------------- 看门狗配置边界


def test_watchdog_timeout_cannot_exceed_hard_limit() -> None:
    """阈值超过硬上限必须**报错**，不是静默钳制（与 core 配置原则一致）。"""
    with pytest.raises(WatchdogError) as exc_info:
        WatchdogConfig(timeout_seconds=HARD_MAX_HOLD_SECONDS + 1)
    assert "只能收紧" in str(exc_info.value)


def test_watchdog_timeout_must_be_positive() -> None:
    """零或负阈值等于没有看门狗，必须拒绝。"""
    with pytest.raises(WatchdogError):
        WatchdogConfig(timeout_seconds=0)
    with pytest.raises(WatchdogError):
        WatchdogConfig(timeout_seconds=-1)


def test_watchdog_config_from_max_hold_clamps() -> None:
    """按"最大按住时长 × 倍数"构造时自动夹到硬上限以内。"""
    config = WatchdogConfig.from_max_hold(10.0)  # 10 × 2 = 20，远超硬上限
    assert config.timeout_seconds == HARD_MAX_HOLD_SECONDS


def test_watchdog_config_from_max_hold_default_factor() -> None:
    """默认倍数是 2：0.2s 的按住上限 -> 0.4s 的看门狗阈值。"""
    config = WatchdogConfig.from_max_hold(0.2)
    assert config.timeout_seconds == pytest.approx(0.2 * DEFAULT_TIMEOUT_FACTOR)


def test_watchdog_rejects_bad_manager() -> None:
    """manager 类型不对必须报错。"""
    with pytest.raises(WatchdogError):
        KeyWatchdog("not-a-manager")  # type: ignore[arg-type]


# ---------------------------------------------------------------- 与 loop 集成


def test_runner_owns_key_state_by_default() -> None:
    """未注入时 runner 自建 KeyStateManager 与看门狗（安全默认）。"""
    from tests.test_closed_loop import _build_runner

    runner, _backend, _capture, _validator = _build_runner()
    assert runner.key_state is not None
    assert runner.key_state.snapshot().empty
    assert runner.watchdog_events == ()


def test_runner_rejects_mismatched_watchdog() -> None:
    """watchdog 管辖的管理器必须与传入的 key_state 是同一个。"""
    from decision.strategy import make_strategy
    from loop.runner import ClosedLoopRunner, LoopError
    from perception.self_locator import SelfLocator
    from safety.validator import SafetyValidator
    from tests.test_closed_loop import (
        _identity_mapper,
        _MiniWorld,
        _MiniWorldCapture,
        _RecordingBackend,
    )

    world = _MiniWorld(60, 120)
    backend = _RecordingBackend(world)
    other_manager = KeyStateManager(backend)
    watchdog = KeyWatchdog(other_manager)
    with pytest.raises(LoopError) as exc_info:
        ClosedLoopRunner(
            capture=_MiniWorldCapture(world),
            locator=SelfLocator(),
            mapper=_identity_mapper(),
            backend=backend,
            validator=SafetyValidator(),
            strategy=make_strategy(),
            key_state=KeyStateManager(backend),  # 与 watchdog 管辖的不是同一个
            watchdog=watchdog,
            sleep=lambda _s: None,
        )
    assert "同一个" in str(exc_info.value)

# ---------------------------------------------------------------- 复合键时序


class RecordingSleep:
    """记录等待时长而不真的等待，让时序断言完全确定性。"""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(round(seconds, 6))

    @property
    def total(self) -> float:
        return sum(self.waits)


def test_opposite_switch_waits_gap_between_release_and_press(
    backend: FakeBackend,
) -> None:
    """**核心要求**：左切右时，松开与按下之间必须有间隙。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, sleep=sleeper, opposite_gap_ms=40)
    manager.sync(["right"])
    backend.calls.clear()
    sleeper.waits.clear()

    manager.sync(["left"])

    assert backend.calls == [("release", "right"), ("press", "left")]
    assert sleeper.waits == [pytest.approx(0.04)], (
        "反向切换必须留 40ms 间隙，否则游戏判为同时按下"
    )


def test_cooperative_key_presses_before_release(backend: FakeBackend) -> None:
    """**核心要求**：复合键要重叠——新键先按下，旧键后松开。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(
        backend, keymap=SEMANTIC_KEYMAP, sleep=sleeper, overlap_ms=40
    )
    manager.sync(["right"])
    backend.calls.clear()
    sleeper.waits.clear()

    manager.sync(["jump"])  # 松 right、按 jump：jump 不在 horizontal 轴 -> 协同

    assert backend.calls == [("press", "space"), ("release", "right")], (
        f"复合键必须重叠：新键先按下。实际调用序列：{backend.calls}"
    )
    assert sleeper.waits == [pytest.approx(0.04)], (
        "重叠期间必须等待 overlap_ms 再松旧键"
    )


def test_pure_addition_does_not_wait(backend: FakeBackend) -> None:
    """只新增键、不释放任何键时不该产生等待（没有重叠可言）。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, keymap=SEMANTIC_KEYMAP, sleep=sleeper)
    manager.sync(["left"])
    sleeper.waits.clear()
    manager.sync(["left", "jump"])
    assert sleeper.waits == [], "无键释放时不该等待"


def test_idempotent_sync_never_waits(backend: FakeBackend) -> None:
    """重复 sync 同一集合不得产生任何等待。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, keymap=SEMANTIC_KEYMAP, sleep=sleeper)
    manager.sync(["left", "jump"])
    sleeper.waits.clear()
    for _ in range(5):
        manager.sync(["left", "jump"])
    assert sleeper.waits == [], "幂等调用不得引入延迟"


def test_release_all_does_not_wait(backend: FakeBackend) -> None:
    """停止路径必须立刻松开，不能因为时序参数而拖慢。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, sleep=sleeper)
    manager.sync(["left"])
    sleeper.waits.clear()
    manager.release_all()
    assert sleeper.waits == [], "紧急释放路径不得等待"


def test_timing_params_are_configurable(backend: FakeBackend) -> None:
    """时序参数必须可配置，不能写死。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, sleep=sleeper, opposite_gap_ms=70)
    assert manager.opposite_gap_seconds == pytest.approx(0.07)
    manager.sync(["right"])
    sleeper.waits.clear()
    manager.sync(["left"])
    assert sleeper.waits == [pytest.approx(0.07)]


def test_total_wait_seconds_accumulates(backend: FakeBackend) -> None:
    """累计等待时长可查询（审计用）。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(backend, sleep=sleeper, opposite_gap_ms=30)
    manager.sync(["right"])
    manager.sync(["left"])
    manager.sync(["right"])
    assert manager.total_wait_seconds == pytest.approx(0.06)


def test_zero_timing_does_not_call_sleep(backend: FakeBackend) -> None:
    """参数为 0 时不应调用 sleep（避免无意义的系统调用）。"""
    sleeper = RecordingSleep()
    manager = KeyStateManager(
        backend, sleep=sleeper, overlap_ms=0, opposite_gap_ms=0
    )
    manager.sync(["right"])
    manager.sync(["left"])
    assert sleeper.waits == []


def test_rejects_non_numeric_timing(backend: FakeBackend) -> None:
    """非数字的时序参数必须报错。"""
    with pytest.raises(KeyStateError):
        KeyStateManager(backend, overlap_ms="fast")  # type: ignore[arg-type]


def test_rejects_negative_timing(backend: FakeBackend) -> None:
    """负数时序参数必须报错。"""
    with pytest.raises(KeyStateError):
        KeyStateManager(backend, opposite_gap_ms=-1)
