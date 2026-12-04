"""从 core 配置构造 loop 运行所需的依赖（P0-2 配置接入）。

为什么单独一个模块
==================

`loop/runner.py` 是纯执行逻辑：它接受已构造好的 `capture` / `backend` /
`validator` / `key_state` / `watchdog`，自己不读配置。
这样它才能被测试用假对象直接驱动，而不必造一份配置文件。

但"谁来读配置、谁来组装"必须有个确定的地方——否则每个入口脚本
（`scripts/run_closed_loop_probe.py`、`scripts/random_walk_probe.py`…）
都会各写一份，迟早漂移。本模块就是那个唯一的地方。

分工
====

| 层 | 职责 |
| --- | --- |
| `core.config` | 读文件、校验、给出 `AppConfig` |
| `loop.wiring`（本模块） | 把 `AppConfig` 翻译成各层的构造参数 |
| `loop.runner` | 只做执行，不读配置 |

**安全参数只收紧**：本模块构造 `LoopLimits` / `WatchdogConfig` / `SafetyValidator`
时，配置值只能比代码硬上限更保守。配置写超限会在这里抛错（不是静默钳制）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from capture.provider import Frame, Roi
from core.config import AppConfig
from decision.scene_tuner import SceneTuner
from input.backend import InputBackend, ScreenBounds
from input.factory import BACKEND_SOFTWARE, BackendConfig, create_backend
from input.key_state import DEFAULT_AXIS_GROUPS, KeyStateManager

# 运动控制参数与闭环上限的构造入口。放在这里是为了让脚本只依赖 wiring，
# 不必自己去 import runner 的内部结构（保持分层）。
from loop.motion_engine import MotionEngine, MotionProfile, PassiveSpeedEstimator
from loop.runner import LoopLimits, MotionConfig  # noqa: E402
from loop.survival import HealthMonitor, SurvivalGuard
from safety.validator import RateLimitConfig, SafetyValidator
from safety.watchdog import KeyWatchdog, WatchdogConfig

LOGGER = logging.getLogger(__name__)

#: 配置里的 `input.backend` 取值 -> 工厂的 kind。配置用短名（software/hardware/vm），
#: 工厂用长名（software/hardware_isolation/vm_isolated），这里做唯一一次翻译。
_BACKEND_KIND_MAP: Final[dict[str, str]] = {
    "software": BACKEND_SOFTWARE,
    "hardware": "hardware_isolation",
    "vm": "vm_isolated",
}

#: 默认目标窗口范围（配置未给 capture.roi 时使用）。
DEFAULT_BOUNDS: Final[ScreenBounds] = ScreenBounds(width=1920, height=1080)


class WiringError(RuntimeError):
    """配置无法翻译成运行时依赖。"""


@dataclass(frozen=True, slots=True)
class RuntimeWiring:
    """一次装配的产物：可直接喂给 `ClosedLoopRunner`。"""

    backend: InputBackend
    validator: SafetyValidator
    key_state: KeyStateManager
    watchdog: KeyWatchdog
    #: 本次装配用到的配置来源快照（审计用）。
    config_source: str
    #: 动态刹车引擎（被动测速 + 刹车距离），主循环直接使用。
    motion_engine: MotionEngine | None = None
    #: 分场景档位学习器（带磁盘熔断状态），主循环动作选择使用。
    scene_tuner: SceneTuner | None = None
    #: 保命层：血条自检 + 低血喝药（未注入 hp_reader 时内部安全跳过）。
    health_monitor: HealthMonitor | None = None
    survival: SurvivalGuard | None = None
    #: 血条读取器（由入口注入；未注入时保命层整体跳过）。
    hp_reader: Callable[[Frame], float | None] | None = None
    #: 血条 ROI：白边自检只喂这块裁剪图，未注入时跳过白边校验。
    hp_roi: Roi | None = None
    #: MP 读取器：本轮只做参数预留，不做图像识别。
    mp_reader: Callable[[Frame], float | None] | None = None

    def describe(self) -> str:
        """人类可读描述，供启动日志使用。"""
        snapshot = self.key_state.snapshot()
        return (
            f"RuntimeWiring(backend={type(self.backend).__name__}, "
            f"rate_limit={self.validator.allowed_keys and 'on'}, "
            f"watchdog={self.watchdog.config.timeout_seconds:.2f}s, "
            f"release_opposite_first={self.key_state.release_opposite_first}, "
            f"pressed={sorted(snapshot.pressed_semantic)})"
        )


def build_bounds(config: AppConfig) -> ScreenBounds:
    """从配置推导目标窗口范围。

    `capture.roi` 给的是窗口内区域；没有它时退回默认 1920x1080。
    """
    roi = config.capture.roi
    if roi is None:
        return DEFAULT_BOUNDS
    left, top, width, height = roi
    if width <= 0 or height <= 0:
        raise WiringError(f"capture.roi 的宽高必须为正，实际 {width}x{height}")
    return ScreenBounds(width=width, height=height)


def build_backend(config: AppConfig, *, bounds: ScreenBounds | None = None) -> InputBackend:
    """按配置创建输入后端。"""
    raw = config.input.backend
    kind = _BACKEND_KIND_MAP.get(raw)
    if kind is None:
        raise WiringError(
            f"未知的 input.backend {raw!r}，允许：{sorted(_BACKEND_KIND_MAP)}"
        )
    return create_backend(
        BackendConfig(kind=kind, bounds=DEFAULT_BOUNDS if bounds is None else bounds)
    )


def build_validator(config: AppConfig, *, bounds: ScreenBounds | None = None) -> SafetyValidator:
    """按配置创建安全校验器。

    `safety.max_actions_per_second` 直接作为速率限制的 `max_events`（1 秒窗口）。
    该值在 `core.config` 里已经被硬上限约束过，这里不再重复夹紧。
    """
    safety = config.safety
    return SafetyValidator(
        bounds=bounds,
        forbidden_keys=safety.forbidden_keys,
        rate_limit=RateLimitConfig(
            max_events=safety.max_actions_per_second,
            window_seconds=1.0,
        ),
    )


def build_key_state(config: AppConfig, backend: InputBackend) -> KeyStateManager:
    """按配置创建按键状态管理器。

    轴分组用语义名（left/right/up/down），键位映射来自 `config.input.keymap`，
    因此**换键位不需要改代码**，轴互斥逻辑也不受影响。
    """
    keymap = {str(name): str(key) for name, key in config.input.keymap.items()}
    # 配置里的键位名是**后端使用的物理键名**（如 "altleft"）；这里保持原样，
    # 由后端做最终合法性校验（只有后端才知道自己支持哪些键）。
    # 注意：本模块不得提及具体键鼠库名——硬约束 2 要求该库只在 input/ 包内出现。
    return KeyStateManager(
        backend,
        keymap=keymap,
        axis_groups=DEFAULT_AXIS_GROUPS,
        release_opposite_first=config.input.release_opposite_first,
        # 复合键重叠 / 反向键间隙：来自总监的实战经验，可配置。
        overlap_ms=config.input.overlap_ms,
        opposite_gap_ms=config.input.opposite_gap_ms,
    )


def build_watchdog(config: AppConfig, key_state: KeyStateManager) -> KeyWatchdog:
    """按配置创建死锁看门狗。

    阈值 = 2 × 单次最大按住时长，并受 `HARD_MAX_HOLD_SECONDS` 硬上限约束。
    配置里没有独立的看门狗阈值项——这是有意的：让阈值跟着按住时长自动走，
    避免"改了按住时长忘了改看门狗"导致误杀或漏杀。
    """
    # 看门狗阈值必须覆盖**持续按住**，不能只看单次脉冲的 hold_max。
    #
    # 【2026-11-29】方案 B 改为"持续按住直到预测停车点"，一次直线行走
    # 会按住 2~4 秒。若仍按 hold_max(0.2s) x 2 = 0.4s 设阈值，
    # 看门狗会在正常行走中途强制断键，把顺滑移动打断成"走一下停一下"
    # ——正是要修的病。
    #
    # 因此阈值取 max(脉冲阈值, 持续按住上限 + 余量)，
    # 但仍受 HARD_MAX_HOLD_SECONDS 硬上限约束（只能收紧不能放宽）。
    # 注意 from_max_hold 内部会再乘 DEFAULT_TIMEOUT_FACTOR(2.0)，
    # 所以这里传的是"单次按住上限"本身，不是已经加过余量的阈值。
    # （踩过的坑：传 2.5 进去，结果被乘成 5.0，直接顶到硬上限。）
    max_hold = max(
        float(config.input.hold_max),
        float(config.motion.max_sustain_seconds),
    )
    return KeyWatchdog(
        key_state,
        config=WatchdogConfig.from_max_hold(max_hold),
    )


def wire_runtime(
    config: AppConfig,
    *,
    bounds: ScreenBounds | None = None,
    hp_reader: Callable[[Frame], float | None] | None = None,
    hp_roi: Roi | None = None,
    hp_cropper: Callable[[Frame], object] | None = None,
    mp_reader: Callable[[Frame], float | None] | None = None,
) -> RuntimeWiring:
    """一次性装配全部运行时依赖。

    这是 `loop` 层读配置的**唯一入口**。任何脚本/入口都应该调它，
    而不是自己拼 `SoftwareInputBackend(...)` + `SafetyValidator(...)`。

    参数
    ----
    config:
        已加载并校验过的 `AppConfig`。
    bounds:
        目标窗口范围覆盖。缺省时按 `capture.roi` 推导（无 roi 则 1920x1080）。

        为什么需要这个参数：真机脚本在绑窗口后才知道真实客户区尺寸，
        而这个尺寸不该写进配置文件（换窗口/换分辨率就失效）。
        有它之后，**所有**脚本都能走本函数，不必为了"我有真实尺寸"而
        保留一份手写装配——手写装配会漏掉 key_state 与 watchdog。
    """
    if not isinstance(config, AppConfig):
        raise WiringError(f"config 必须是 AppConfig，实际：{type(config).__name__}")

    effective_bounds = build_bounds(config) if bounds is None else bounds
    backend = build_backend(config, bounds=effective_bounds)
    validator = build_validator(config, bounds=effective_bounds)
    key_state = build_key_state(config, backend)
    watchdog = build_watchdog(config, key_state)
    # kill switch 必须真的能停住后端：装配时自动绑定，调用方无需记得绑。
    validator.bind_backend(backend)

    health_monitor = build_health_monitor(config)
    survival = build_survival(
        config,
        key_state=key_state,
        hp_reader=hp_reader,
        hp_roi=hp_roi,
        hp_cropper=hp_cropper,
    )

    wiring = RuntimeWiring(
        backend=backend,
        validator=validator,
        key_state=key_state,
        watchdog=watchdog,
        config_source=_describe_source(config),
        motion_engine=build_motion_engine(config),
        scene_tuner=build_scene_tuner(config),
        health_monitor=health_monitor,
        survival=survival,
        hp_reader=hp_reader,
        hp_roi=hp_roi,
        mp_reader=mp_reader,
    )
    LOGGER.info("运行时装配完成：%s", wiring.describe())
    return wiring


def build_motion_config(config: AppConfig) -> MotionConfig:
    """按配置创建运动物理参数（方案 B：持续按住 + 预测刹车）。

    这是 `loop` 层读 `[motion]` 段的**唯一入口**——脚本不得自己拼参数，
    否则又会出现"改了配置但代码里写死另一套值"的老毛病。

    参数
    ----
    config: 已加载并校验过的 `AppConfig`。
    """
    section = config.motion
    return MotionConfig(
        input_delay=float(section.input_delay),
        control_period=float(section.control_period),
        max_sustain_seconds=float(section.max_sustain_seconds),
        stuck_timeout_s=float(section.stuck_timeout_s),
        stuck_eps_px=float(section.stuck_eps_px),
        escape_reverse_s=float(section.escape_reverse_s),
        fine_tolerance_px=float(section.fine_tolerance_px),
        fine_press_s=float(section.fine_press_s),
        fine_release_s=float(section.fine_release_s),
    )


def build_motion_engine(config: AppConfig) -> MotionEngine:
    """按配置创建动态刹车引擎（被动测速 + 动态刹车距离）。

    速度不再来自 ``push_accel`` / ``drag_accel`` / ``max_speed`` 这些写死常量，
    而是由 ``PassiveSpeedEstimator`` 在真机运行中被动实测。
    """
    section = config.motion
    return MotionEngine(
        PassiveSpeedEstimator(),
        MotionProfile(latency=float(section.input_delay)),
    )


def build_scene_tuner(config: AppConfig) -> SceneTuner:
    """按配置创建带磁盘熔断状态的档位学习器。

    冷却状态写入 ``<root>/.tmp/scene_tuner_state.json``（相对路径，不写死本机路径），
    因此重启进程也无法绕过 5 分钟冷却。
    """
    state_path = config.root / ".tmp" / "scene_tuner_state.json"
    return SceneTuner(state_path=state_path)


def build_health_monitor(config: AppConfig) -> HealthMonitor:
    """按配置构造保命层血线。

    HP 喝药阈值直接复用 ``loop.hp_potion_percent``（50 表示 50%）；
    危险血线沿用 ``survival.CRITICAL_HP_RATIO``，并夹到不高于低血线，
    保证配置允许的最小值 10% 也能构造出合法的 HealthMonitor。
    """
    low = float(config.loop.hp_potion_percent) / 100.0
    critical = min(0.2, low)
    return HealthMonitor(low_ratio=low, critical_ratio=critical)


def build_survival(
    config: AppConfig,
    *,
    key_state: KeyStateManager,
    hp_reader: Callable[[Frame], float | None] | None = None,
    hp_roi: Roi | None = None,
    hp_cropper: Callable[[Frame], object] | None = None,
) -> SurvivalGuard:
    """构造保命层守卫。

    ``hp_reader`` 为 None 时守卫内部整体跳过；``hp_roi`` / ``hp_cropper``
    都未提供时跳过白边校验（绝不拿整帧去跑白边判据）。
    """
    return SurvivalGuard(
        build_health_monitor(config),
        hp_reader=hp_reader,
        hp_roi=hp_roi,
        hp_cropper=hp_cropper,
        key_state=key_state,
    )


def build_loop_limits(config: AppConfig) -> LoopLimits:
    """按配置创建闭环安全上限。

    只把 `[motion]` 里的**卡死宽容度**接进来；其余上限仍用代码默认值
    （安全参数只能收紧，不开放给配置文件任意放宽）。
    """
    return LoopLimits(
        stuck_timeout_seconds=float(config.motion.stuck_timeout_s),
    )


def _describe_source(config: AppConfig) -> str:
    """汇总配置来源，供审计日志使用。"""
    layers = sorted(set(config.provenance.values()))
    return " <- ".join(layers) if layers else "unknown"
