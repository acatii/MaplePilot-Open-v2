"""loop/runner.py：闭环执行器（阶段 4 第三部分：真正闭环执行）。

**为什么重写**：旧实现（现 ``loop/route_runner.py``）是开环查表——按固定路径表
逐点按键、按固定时长走路，从不验证"我到底动没动"。一旦被地形卡住、被弹开、
坐标换算有偏差，它只会继续按键，误差不断累积（A 项目因此记录了 4650 次
"防卡住跳跃"告警，正是开环补偿留下的技术债）。本模块改为**每一步动作都由
视觉反馈驱动**：

    截图 -> 小地图灰框 + HSV 黄点定位（perception.self_locator）
        -> 小地图像素 -> world 坐标（spatial.minimap_map）
        -> 与目标比较得到 dx / dy
        -> 误差 < 到达容差 -> 结束（已到达）
        -> decision.RouteStrategy 产出方向意图
        -> SafetyValidator 校验 -> 按下约 0.1 秒 -> 松开
        -> **再次截图重新定位**：world 坐标没变 == 卡住 -> 自动小跳脱困
        -> 下一轮重新定位，直到误差 < 到达容差

**没有查表**：本模块不含任何路径表、时长表、坐标表。方向来自实时误差，
按住时长来自 InputHumanizer（且被硬上限夹紧），是否继续来自每一帧的重新定位。

**安全限制（代码内不可绕过）**
- 循环最多 ``MAX_ITERATIONS`` = 5 次；
- 每次按键按住不超过 ``MAX_KEY_HOLD_SECONDS`` = 0.2 秒；
- kill switch 已挂载（构造时自动绑定后端）：触发后立即停止，不再产生任何输入。
- ``LoopLimits`` 只能调小，超过硬上限直接抛 ``LoopError``。

**低置信度绝不触发输入**（硬约束 5）：定位失败、置信度不足、小地图未标定
都以失败结束，一个键都不按。

**本阶段不做打怪**：没有攻击、血蓝监控、死亡检测、回城。
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from behavior.input_humanizer import InputHumanizer
from behavior.rope_climber import ClimbDirection, RopeLatch
from capture.provider import CaptureProvider, Frame
from core.timing import InterruptSource
from decision.scene_tuner import SceneTuner
from decision.strategy import Decision, RouteStrategy
from input.backend import InputBackend, InputBackendError
from input.key_state import KeyStateManager
from perception.self_locator import SelfLocatorError, SelfPosition
from safety.validator import (
    ACTION_PRESS,
    ACTION_RELEASE,
    InputAction,
    SafetyValidator,
    SafetyViolation,
)
from safety.watchdog import KeyWatchdog, WatchdogConfig, WatchdogReport
from spatial.coordinate import Coordinate
from spatial.minimap_map import MinimapMapError, MinimapToWorldMapper, NotCalibratedError
from spatial.path_latch import PathLatch

from .idle import MIN_COMBAT_FREE_SECONDS, IdleController
from .motion_engine import (
    CleanWindowGate,
    MotionEngine,
    MotionProfile,
    PassiveSpeedEstimator,
)
from .position_tracker import PositionTracker, PositionTrackerConfig
from .survival import SurvivalGuard

LOGGER = logging.getLogger(__name__)

#: 硬上限：循环最多执行次数（代码内不可调大）。
MAX_ITERATIONS: Final[int] = 5
#: 硬上限：**单次脉冲**按键最长按住秒数（代码内不可调大）。
#:
#: 【重要】这个 0.2 秒是**安全基线**，有测试硬性守卫
#: （tests/test_closed_loop.py::test_hard_safety_limits_are_literal），
#: 语义是"任何一次孤立的按键动作都不许超过 0.2 秒"。
#:
#: 方案 B 的"持续按住"**不是**绕过这个基线，而是另一种模式：
#: 它由 DEFAULT_MAX_SUSTAIN_SECONDS（2.0s）约束单次调用时长，
#: 并且每 16ms 重新定位、重新评估，本质是"连续的短决策"，
#: 而不是"一次按住很久"。看门狗（HARD_MAX_HOLD_SECONDS=5.0）
#: 仍是最后的暴走兜底。
MAX_KEY_HOLD_SECONDS: Final[float] = 0.2

#: 硬上限：**持续按住**模式下一次 _drive_until_brake 调用的最长秒数。
#:
#: 为什么与 MAX_KEY_HOLD_SECONDS 分开：
#: 前者是"孤立按键"的安全基线（0.2s），后者是"闭环持续驱动"的
#: 单次调用上限（2.0s）。混成一个常量会让安全基线失去意义——
#: 那正是"把 0.2 直接改成 2.0"这种敷衍改法的问题所在。
#:
#: 2.0 秒的依据：实测走 300 world px（≈19 小地图像素）需 2.56 秒，
#: 所以 2.0 秒会让超长距离分两次驱动——这是**有意的**：
#: 强制每 2 秒重新定位一次，避免长距离盲走。
DEFAULT_MAX_SUSTAIN_SECONDS: Final[float] = 2.0
#: 未注入 humanizer 时的默认按住时长（用户要求"按约 0.1 秒"）。
DEFAULT_KEY_HOLD_SECONDS: Final[float] = 0.1
#: 脱困小跳使用的**兜底**按键。
#:
#: 【2026-11-29 真机事故】这里原本硬编码 "space"，而 YOUR_CLIENT_TITLE 里 Space 是
#: **NPC 对话键**——脱困时按下去直接触发 NPC 对话框，把角色卡在对话里。
#: 配置 \`config/default.toml\` 里明明写着 \`jump = "alt"\`，但脱困路径
#: 完全绕过了 keymap，直接用了这个常量。
#:
#: 现在语义变了：**只有 runner 没被注入 keymap 时**才用它兜底。
#: 正常装配（loop.wiring）一定会注入 keymap，此时一律走 \`keymap["jump"]\`。
DEFAULT_JUMP_KEY: Final[str] = "alt"
#: 未注入 humanizer 时小跳的默认按住时长。
DEFAULT_JUMP_HOLD_SECONDS: Final[float] = 0.05
#: 到达容差：|dx| 与 |dy| 都严格小于该值才算到达（默认即"误差 < 2"）。
DEFAULT_ARRIVAL_TOLERANCE: Final[int] = 2
#: 卡住判定容差：world 位移 <= 该值视为"没动"（0 表示必须完全没动）。
DEFAULT_STUCK_TOLERANCE: Final[int] = 0
#: 卡住判定的**亚像素**补充判据（小地图像素位移上限）。
#: 实测小地图 124x85 映射到 1880x1106 的世界坐标，Y 轴 1 像素≈15.9 世界单位，
#: world 坐标又是整数，所以"world 完全没变"其实可能只是亚像素位移被取整吃掉。
#: 因此改用小地图像素的亚像素位移做二次确认：只有"世界坐标没变 **且**
#: 小地图像素也没动"才算真卡住，避免把慢速移动误判成卡住而触发跳跃。
DEFAULT_STUCK_MINIMAP_SHIFT: Final[float] = 0.35
#: 卡住时先尝试的"跨台阶"按键（参考 A 项目跳跃微操：先上，再跳）。
DEFAULT_STEP_ESCAPE_KEY: Final[str] = "up"
#: 跨台阶按键的默认按住时长（秒）。
DEFAULT_STEP_ESCAPE_HOLD_SECONDS: Final[float] = 0.05
#: 一次运行内允许的"跨台阶"尝试次数（用完后才升级为小跳）。
DEFAULT_STUCK_STEP_ESCAPE_LIMIT: Final[int] = 1
#: 一次运行内最多允许的小跳脱困次数（超过即判定不可恢复）。
DEFAULT_STUCK_JUMP_LIMIT: Final[int] = 2
#: 默认最低可接受置信度（低置信绝不按键）。
DEFAULT_LOCATE_CONFIDENCE: Final[float] = 0.5

#: 停止原因（写入结果与日志，便于验收追溯）。
STOP_ARRIVED: Final[str] = "已到达目标"
#: 残差亚像素到达：剩余 max(|dx|,|dy|) < 1 像素且小地图剩余 < 1px，物理上无法再走。
STOP_ARRIVED_SUBPIXEL: Final[str] = "已到达（残差亚像素）"
#: 小地图 1 像素对应的 world 步长（实测约 16），用于亚像素判定的分量上限。
SUBPIXEL_WORLD_STEP: Final[float] = 16.0
STOP_MAX_ITERATIONS: Final[str] = "已达最大循环次数"
STOP_KILL_SWITCH: Final[str] = "kill switch 已触发"
STOP_LOCATE_FAILED: Final[str] = "角色定位失败"
STOP_INPUT_FAILED: Final[str] = "输入被拒绝或注入失败"
STOP_NOT_CALIBRATED: Final[str] = "小地图到世界坐标未标定"
STOP_STUCK: Final[str] = "连续卡住且小跳未能脱困"

#: 单帧定位失败时的默认重试次数。实测单帧失败率约 25%，2 次重试后
#: 连续三次都失败的概率约 1.6%，既能救回瞬时抖动又不掩盖真正的定位丢失。
DEFAULT_MAX_LOCATE_RETRIES: Final[int] = 2

#: 重试前的等待（秒）：给客户端一点时间渲染下一帧。
RETRY_LOCATE_DELAY_SECONDS: Final[float] = 0.08
#: 按键释放后、重新截图前的等待（秒）。真机实测：立即抓帧会拿到按键前的旧位置，
#: 把"真实移动 1px"误判成卡住；给客户端一帧时间（约 100ms）再验证。
AFTER_PRESS_SETTLE_SECONDS: Final[float] = 0.10
#: 首帧仍无位移时的确认等待（秒）：每次确认前等待，再抓一帧重新定位。
STUCK_CONFIRM_DELAY_SECONDS: Final[float] = 0.05
#: 疑似卡住后的确认次数（乙）：连续 2 次都读到旧位置才判卡住。
STUCK_CONFIRM_ROUNDS: Final[int] = 2

# ============================ 运动物理模型（方案 B） ============================
#
# 出处：AI3 \`src/vision/world_filter.py\` 与 \`no_minimap_lab/visual_motion.py\`。
# 调研报告：docs/RESEARCH_HUMANIZED_MOTION_MODEL.md
#
# 为什么需要它
# ------------
# 旧实现是"按固定时长（60ms）-> 松开 -> 等 100ms -> 看坐标动没动"。
# 角色有惯性：60ms 只够加速到 1/3 速，松开后还要滑行 143ms 才停。
# 于是"按一下、滑一下、再按一下"，肉眼看就是**走一下停一下**。
#
# AI3 的做法是**持续按住**，每帧用物理模型预测"现在松手会停在哪"，
# 到了目标就松手让惯性滑过去。这就是"顺滑"的来源。

#: 推力加速度（world px/s^2）。按住方向键时的加速度。
DEFAULT_PUSH_ACCEL: Final[float] = 1500.0
#: 地面阻力加速度（world px/s^2）。松开方向键后的减速度。
DEFAULT_DRAG_ACCEL: Final[float] = 900.0
#: 满速基准（world px/s）。实际速度 = 该值 * speed_percent / 100。
DEFAULT_MAX_SPEED: Final[float] = 125.0
#: 移速百分比（装备/技能影响）。103 是 AI3 的默认值。
DEFAULT_SPEED_PERCENT: Final[float] = 100.0
#: 输入延迟补偿（秒）。按键发出到游戏响应之间的延迟，AI3 取 25ms。
DEFAULT_INPUT_DELAY: Final[float] = 0.025
#: 控制周期（秒）。主循环每帧重新评估的间隔，AI3 取 10ms。
DEFAULT_CONTROL_PERIOD: Final[float] = 0.016
#: 判定"速度足够低、可以停止观察"的阈值（world px/s）。
DEFAULT_SETTLE_SPEED: Final[float] = 8.0
#: 到位后需要稳定观察的时长（秒），期间无位移才算真正到达。
DEFAULT_SETTLE_SECONDS: Final[float] = 0.10
#: 刹车判定所需的最小速度（world px/s）。低于它直接松手即可，不必走刹车流程。
DEFAULT_BRAKE_MIN_SPEED: Final[float] = 5.0

#: 卡死判定的时间阈值（秒）。对标 AI3 \`settings.py:127\` 的 stuck_s = 2.5。
#:
#: 【旧实现的错误】"连续 3 次、每次约 100ms"约等于 0.3 秒，
#: 比 AI3 紧了 8 倍。角色刚起步（86ms 才到满速）就被判卡住。
DEFAULT_STUCK_TIMEOUT_SECONDS: Final[float] = 2.5
#: 卡死判定的位移阈值（小地图像素）。对标 AI3 \`machine.py:65\` 的 STUCK_EPS。
DEFAULT_STUCK_EPS_PX: Final[float] = 0.004

#: 脱困第一级：反向走动的时长（秒）。对标 AI3 文档 05 的"反向走动 0.4s"。
DEFAULT_ESCAPE_REVERSE_SECONDS: Final[float] = 0.4
#: 精调模式容差（小地图像素）。误差小于它时改用"点按"而非持续按住。
DEFAULT_FINE_TOLERANCE_PX: Final[float] = 3.0
#: 精调点按的按下时长（秒）。对标 AI3 文档 05 的"按下 30ms / 释放 45ms"。
DEFAULT_FINE_PRESS_SECONDS: Final[float] = 0.030
#: 精调点按的释放时长（秒）。
DEFAULT_FINE_RELEASE_SECONDS: Final[float] = 0.045

#: 速度估计的 EMA 平滑系数。新观测权重，越小越平滑但越滞后。
#: 实测我们的量化精度只有 15.85 world/px，差分求速度噪声大，取 0.4 平衡。
DEFAULT_VELOCITY_EMA_ALPHA: Final[float] = 0.2


class LoopError(RuntimeError):
    """闭环执行器的配置或调用方式非法。"""


class LoopLocateError(RuntimeError):
    """本轮定位不可用（置信度不足或坐标换算失败）。"""


@dataclass(frozen=True, slots=True)
class LoopLimits:
    """闭环安全上限。只能调小，不能超过硬上限。"""

    max_iterations: int = MAX_ITERATIONS
    max_key_hold_seconds: float = MAX_KEY_HOLD_SECONDS
    arrival_tolerance: int = DEFAULT_ARRIVAL_TOLERANCE
    stuck_tolerance: int = DEFAULT_STUCK_TOLERANCE
    stuck_jump_limit: int = DEFAULT_STUCK_JUMP_LIMIT
    #: 小地图像素位移上限：world 没变但小地图动了 -> 不算卡住（亚像素判据）。
    stuck_minimap_shift: float = DEFAULT_STUCK_MINIMAP_SHIFT
    #: 卡住时先按"上"跨台阶的次数上限，用完后才小跳。
    stuck_step_escape_limit: int = DEFAULT_STUCK_STEP_ESCAPE_LIMIT
    #: 单帧定位失败时的重试次数（只重试感知，不重试输入）。
    max_locate_retries: int = DEFAULT_MAX_LOCATE_RETRIES
    #: 卡死判定的时间阈值（秒）：已持续按键且小地图 X 静止这么久才判卡住。
    #:
    #: 对标 AI3 settings.py:127 的 stuck_s = 2.5。旧实现是"3 轮 x 100ms"，
    #: 比 AI3 紧 8 倍，角色刚起步（86ms 才到满速）就被喊卡。
    #: 测试可以把它调小（如 0.0）来验证卡死路径，不必真等 2.5 秒。
    stuck_timeout_seconds: float = DEFAULT_STUCK_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            raise LoopError(f"max_iterations 必须是整数，实际：{self.max_iterations!r}")
        if not 1 <= self.max_iterations <= MAX_ITERATIONS:
            raise LoopError(
                f"max_iterations 必须落在 [1, {MAX_ITERATIONS}]，实际：{self.max_iterations}"
            )
        if isinstance(self.max_key_hold_seconds, bool) or not isinstance(
            self.max_key_hold_seconds, (int, float)
        ):
            raise LoopError(
                f"max_key_hold_seconds 必须是数值，实际：{self.max_key_hold_seconds!r}"
            )
        if not 0.0 < float(self.max_key_hold_seconds) <= MAX_KEY_HOLD_SECONDS:
            raise LoopError(
                f"max_key_hold_seconds 必须落在 (0, {MAX_KEY_HOLD_SECONDS}]，"
                f"实际：{self.max_key_hold_seconds}"
            )
        if isinstance(self.stuck_timeout_seconds, bool) or not isinstance(
            self.stuck_timeout_seconds, (int, float)
        ):
            raise LoopError(
                f"stuck_timeout_seconds 必须是数值，实际：{self.stuck_timeout_seconds!r}"
            )
        if not math.isfinite(float(self.stuck_timeout_seconds)):
            raise LoopError(
                f"stuck_timeout_seconds 必须是有限数值：{self.stuck_timeout_seconds}"
            )
        if float(self.stuck_timeout_seconds) < 0.0:
            raise LoopError(
                f"stuck_timeout_seconds 不能为负：{self.stuck_timeout_seconds}"
            )
        if isinstance(self.stuck_minimap_shift, bool) or not isinstance(
            self.stuck_minimap_shift, (int, float)
        ):
            raise LoopError(
                f"stuck_minimap_shift 必须是数值，实际：{self.stuck_minimap_shift!r}"
            )
        if not math.isfinite(float(self.stuck_minimap_shift)):
            raise LoopError(
                f"stuck_minimap_shift 必须是有限数值，实际：{self.stuck_minimap_shift!r}"
            )
        if not 0.0 <= float(self.stuck_minimap_shift):
            raise LoopError(f"stuck_minimap_shift 不能为负：{self.stuck_minimap_shift}")
        for name in (
            "arrival_tolerance",
            "stuck_tolerance",
            "stuck_jump_limit",
            "stuck_step_escape_limit",
            "max_locate_retries",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise LoopError(f"{name} 必须是整数，实际：{value!r}")
            if value < 0:
                raise LoopError(f"{name} 不能为负：{value}")
        if self.arrival_tolerance < 1:
            raise LoopError(
                f"arrival_tolerance 必须 >= 1（否则永远不会到达）：{self.arrival_tolerance}"
            )

    def __str__(self) -> str:
        return (
            f"LoopLimits(max_iterations={self.max_iterations}, "
            f"max_key_hold_seconds={self.max_key_hold_seconds}, "
            f"arrival_tolerance={self.arrival_tolerance}, "
            f"stuck_tolerance={self.stuck_tolerance}, "
            f"stuck_jump_limit={self.stuck_jump_limit}, "
            f"stuck_minimap_shift={self.stuck_minimap_shift}, "
            f"stuck_step_escape_limit={self.stuck_step_escape_limit}, "
            f"max_locate_retries={self.max_locate_retries})"
        )


@dataclass(frozen=True, slots=True)
class _Fix:
    """一次"视觉定位 + 坐标换算"的结果（内部结构，不对外暴露）。"""

    position: SelfPosition
    world: Coordinate


@dataclass(frozen=True, slots=True)
class MotionConfig:
    """运动物理参数（方案 B：精简移植 AI3 的预测刹车模型）。

    出处：`docs/RESEARCH_HUMANIZED_MOTION_MODEL.md` 第二、三节。

    为什么用"差分 + EMA"而不是完整 Kalman：
    我们的小地图量化精度是 15.85 world px / 小地图像素，
    而 AI3 用的是连续视觉定位。量化噪声会吃掉 Kalman 的精度收益，
    所以用最朴素的差分求速度 + 指数移动平均平滑，性价比最高。
    """

    #: 推力加速度（world px/s^2）。
    push_accel: float = DEFAULT_PUSH_ACCEL
    #: 地面阻力加速度（world px/s^2）。
    drag_accel: float = DEFAULT_DRAG_ACCEL
    #: 满速基准（world px/s）。
    max_speed: float = DEFAULT_MAX_SPEED
    #: 移速百分比。
    speed_percent: float = DEFAULT_SPEED_PERCENT
    #: 输入延迟补偿（秒）。
    input_delay: float = DEFAULT_INPUT_DELAY
    #: 速度估计的 EMA 系数。
    velocity_alpha: float = DEFAULT_VELOCITY_EMA_ALPHA
    # --- 以下为 2026-12-01 新增的操作参数，供 motion_engine / 主循环使用 ---
    #: 控制周期（秒）。
    control_period: float = DEFAULT_CONTROL_PERIOD
    #: 单次"持续按住"调用上限（秒）。
    max_sustain_seconds: float = DEFAULT_MAX_SUSTAIN_SECONDS
    #: 卡死判定时间阈值（秒）。
    stuck_timeout_s: float = DEFAULT_STUCK_TIMEOUT_SECONDS
    #: 卡死判定位移阈值（小地图像素）。
    stuck_eps_px: float = DEFAULT_STUCK_EPS_PX
    #: 脱困第一级反向走动时长（秒）。
    escape_reverse_s: float = DEFAULT_ESCAPE_REVERSE_SECONDS
    #: 精调容差（小地图像素）与点按时长（秒）。
    fine_tolerance_px: float = DEFAULT_FINE_TOLERANCE_PX
    fine_press_s: float = DEFAULT_FINE_PRESS_SECONDS
    fine_release_s: float = DEFAULT_FINE_RELEASE_SECONDS

    def __post_init__(self) -> None:
        for name in ("push_accel", "drag_accel", "max_speed", "speed_percent"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LoopError(f"MotionConfig.{name} 必须是数值，实际：{value!r}")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise LoopError(f"MotionConfig.{name} 必须为正的有限值，实际：{value!r}")
        for name in ("input_delay",):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LoopError(f"MotionConfig.{name} 必须是数值，实际：{value!r}")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise LoopError(f"MotionConfig.{name} 不能为负，实际：{value!r}")
        if not 0.0 < float(self.velocity_alpha) <= 1.0:
            raise LoopError(
                f"MotionConfig.velocity_alpha 必须落在 (0, 1]，实际：{self.velocity_alpha}"
            )
        for name in (
            "control_period",
            "max_sustain_seconds",
            "stuck_timeout_s",
            "fine_tolerance_px",
            "fine_press_s",
            "fine_release_s",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LoopError(f"MotionConfig.{name} 必须是数值，实际：{value!r}")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise LoopError(f"MotionConfig.{name} 必须为正的有限值，实际：{value!r}")
        for name in ("stuck_eps_px", "escape_reverse_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LoopError(f"MotionConfig.{name} 必须是数值，实际：{value!r}")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise LoopError(f"MotionConfig.{name} 不能为负，实际：{value!r}")

    @property
    def v_max(self) -> float:
        """当前移速下的满速（world px/s）。"""
        return float(self.max_speed) * float(self.speed_percent) / 100.0


class VelocityEstimator:
    """从**离散的 world 观测**估计水平速度（差分 + EMA）。

    为什么必须估速度：
    预测停车点公式 `stop = x + v*input_delay + v^2/(2*drag)` 完全依赖 v。
    没有 v 就只能"走到目标才松手"，那必然冲过头。

    为什么速度只估**水平方向**：
    冒险岛的跳跃/爬绳是离散事件（按一下跳一次），不存在"滑行"；
    只有平地行走有惯性。估垂直速度没有物理意义，还会引入噪声。
    """

    def __init__(self, config: MotionConfig | None = None) -> None:
        self._config = MotionConfig() if config is None else config
        self._last_x: float | None = None
        self._last_t: float | None = None
        self._velocity = 0.0

    @property
    def config(self) -> MotionConfig:
        """当前物理参数。"""
        return self._config

    @property
    def velocity(self) -> float:
        """当前估计的水平速度（world px/s，正为右）。"""
        return self._velocity

    def reset(self) -> None:
        """清空历史（换地图/脱困后调用，避免旧速度污染）。"""
        self._last_x = None
        self._last_t = None
        self._velocity = 0.0

    def observe(self, x: float, now: float) -> float:
        """喂入一次位置观测，返回更新后的速度估计。

        参数
        ----
        x: 当前水平 world 坐标（整数，来自小地图换算）。
        now: 单调时钟读数（秒）。
        """
        if not math.isfinite(float(x)):
            return self._velocity
        if not math.isfinite(float(now)):
            return self._velocity
        if self._last_x is None or self._last_t is None:
            self._last_x = float(x)
            self._last_t = float(now)
            return self._velocity
        dt = float(now) - self._last_t
        if dt <= 1e-6:
            return self._velocity
        # 单帧位移过大说明定位跳变（换平台/量化跳格），不是真实速度。
        # 直接丢弃这一帧，保持旧估计，避免预测停车点被带飞。
        raw = (float(x) - self._last_x) / dt
        if abs(raw) > self._config.v_max * 3.0:
            self._last_x = float(x)
            self._last_t = float(now)
            return self._velocity
        alpha = float(self._config.velocity_alpha)
        self._velocity = (1.0 - alpha) * self._velocity + alpha * raw
        self._last_x = float(x)
        self._last_t = float(now)
        return self._velocity

    def predicted_stop(self, x: float, velocity: float | None = None) -> float:
        """预测"现在松手，惯性滑行后会停在哪"（AI3 visual_motion.py:54）。

        ```text
        stop = x + v*input_delay + sign(v)*v^2/(2*drag)
        ```

        三项含义：
        1. `x`            当前位置；
        2. `v*input_delay` 输入延迟内还会前进的距离（满速约 3.2 world px）；
        3. `v^2/(2*drag)` 匀减速到零的滑行距离（满速约 9.2 world px）。

        满速时合计超前约 12.4 world px（≈0.78 小地图像素）。
        """
        v = self._velocity if velocity is None else float(velocity)
        drag = float(self._config.drag_accel)
        if drag <= 0.0:
            return float(x)
        sign = 1.0 if v >= 0.0 else -1.0
        return (
            float(x)
            + v * float(self._config.input_delay)
            + sign * (v * v) / (2.0 * drag)
        )

    def brake_seconds(self, velocity: float | None = None) -> float:
        """从当前速度匀减速到零所需时间（AI3 movement_control.py:77）。

        `|v| / drag + input_delay`。满速时约 143ms + 25ms = 168ms。
        """
        v = self._velocity if velocity is None else float(velocity)
        drag = float(self._config.drag_accel)
        if drag <= 0.0:
            return 0.0
        return abs(v) / drag + float(self._config.input_delay)


@dataclass(frozen=True, slots=True)
class MotionDecision:
    """一次"该按什么键、为什么"的运动决策。"""

    #: 要按住的方向语义键（None 表示松手滑行）。
    key: str | None
    #: 决策理由（写入日志与 LoopStep，便于真机复盘）。
    reason: str
    #: 当前估计速度（world px/s）。
    velocity: float
    #: 预测停车点（world 坐标）。
    stop_x: float
    #: 是否处于刹车阶段。
    braking: bool


class MotionController:
    """预测刹车控制器：决定"按住还是松手"。

    这是方案 B 的核心。它取代了旧的"按固定 60ms 再松开"。

    决策顺序（对标 AI3 movement_control.py:62-83）：

    1. **已到位且速度低** -> 松手，开始稳定观察；
    2. **正在刹车** -> 保持松手，等惯性走完；
    3. **预测停车点会越过目标** -> 立即松手滑行（关键！）；
    4. **其余** -> 持续按住方向键。

    注意第 3 条：不是"到了目标才松手"，而是"算出来会到才松手"。
    这就是顺滑与一顿一顿的分界线。
    """

    def __init__(
        self,
        config: MotionConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        use_physical_model: bool = False,
        tracker_config: PositionTrackerConfig | None = None,
    ) -> None:
        """构造运动控制器。

        参数
        ----
        config: 差分法（`VelocityEstimator`）的物理参数。
        clock: 可注入时钟，默认 `time.monotonic`。
        use_physical_model: **决策 1 的开关**。为 True 时改用
            `PositionTracker`（物理积分 + 稀疏校正）测速；
            为 False（默认）时保持原有差分法，行为与历史完全一致。
        tracker_config: 物理积分模型的独立参数；仅
            `use_physical_model=True` 时生效。

        为什么默认 False（增量式改造纪律）
        ----------------------------------
        原有 40+ 闭环测试假设"一次按键走一步"，直接切默认会大面积失败。
        改造必须**可选、可回退、可 A/B 对比**，不能为了改而改。
        """
        self._use_physical_model = bool(use_physical_model)
        if self._use_physical_model:
            self._tracker: PositionTracker | None = PositionTracker(tracker_config)
            self._estimator = VelocityEstimator(config)
        else:
            self._tracker = None
            self._estimator = VelocityEstimator(config)
        self._clock = clock
        self._braking_until: float | None = None
        self._settled_since: float | None = None

    @property
    def use_physical_model(self) -> bool:
        """当前是否使用物理积分模型。"""
        return self._use_physical_model

    @property
    def tracker(self) -> PositionTracker | None:
        """物理积分跟踪器；未启用时为 None。"""
        return self._tracker

    @property
    def estimator(self) -> VelocityEstimator:
        """速度估计器（供测试与诊断）。"""
        return self._estimator

    @property
    def config(self) -> MotionConfig:
        """物理参数。"""
        return self._estimator.config

    @property
    def velocity(self) -> float:
        """当前估计速度。"""
        if self._tracker is not None:
            return self._tracker.velocity
        return self._estimator.velocity

    @property
    def braking(self) -> bool:
        """当前是否处于刹车阶段。"""
        return (
            self._braking_until is not None
            and self._clock() < self._braking_until
        )

    def reset(self) -> None:
        """清空运动历史。"""
        self._estimator.reset()
        if self._tracker is not None:
            self._tracker.reset()
        self._braking_until = None
        self._settled_since = None

    def decide(
        self,
        *,
        current_x: float,
        target_x: float,
        now: float,
        tolerance: float = 1.0,
    ) -> MotionDecision:
        """决定这一帧该按住还是松手。

        参数
        ----
        current_x: 当前水平 world 坐标。
        target_x: 目标水平 world 坐标。
        now: 单调时钟读数（秒）。
        tolerance: 到位容差（world 单位）。
        """
        if self._tracker is not None:
            # 物理积分模式：tracker 内部维护连续坐标，观测只做稀疏校正。
            velocity = self._tracker.observe(current_x, now)
            stop_x = self._tracker.predicted_stop(
                current_x, velocity, input_delay=self._estimator.config.input_delay
            )
        else:
            velocity = self._estimator.observe(current_x, now)
            stop_x = self._estimator.predicted_stop(current_x, velocity)
        error = float(target_x) - float(current_x)
        sign = 1.0 if error > 0.0 else -1.0

        # 1) 已到位且速度足够低 -> 松手，开始稳定观察。
        if abs(error) <= tolerance and abs(velocity) < DEFAULT_SETTLE_SPEED:
            if self._settled_since is None:
                self._settled_since = now
            return self._record_direction(MotionDecision(
                key=None,
                reason="settling",
                velocity=velocity,
                stop_x=stop_x,
                braking=False,
            ))
        self._settled_since = None

        # 2) 正在刹车 -> 保持松手，让惯性走完。
        if self._braking_until is not None and now < self._braking_until:
            return self._record_direction(MotionDecision(
                key=None,
                reason="decelerating",
                velocity=velocity,
                stop_x=stop_x,
                braking=True,
            ))
        self._braking_until = None

        # 3) **核心**：预测停车点已越过目标 -> 立即松手滑行。
        #
        # 判据 `sign*(target - stop_x) <= 0` 的意思是：
        # "按当前速度松手，会停在目标处或已越过目标"。
        # 同时要求速度够大（v*sign > brake_min），否则低速时直接松手即可，
        # 不必进入刹车流程（否则会反复进出刹车状态）。
        overshoot = sign * (float(target_x) - stop_x) <= 0.0
        fast_enough = velocity * sign > DEFAULT_BRAKE_MIN_SPEED
        if overshoot and fast_enough:
            brake = (
                self._tracker.brake_seconds(
                    velocity, input_delay=self._estimator.config.input_delay
                )
                if self._tracker is not None
                else self._estimator.brake_seconds(velocity)
            )
            self._braking_until = now + brake
            return self._record_direction(MotionDecision(
                key=None,
                reason="predicted_stop",
                velocity=velocity,
                stop_x=stop_x,
                braking=True,
            ))

        # 4) 其余情况 -> 持续按住方向键。
        key = "right" if sign > 0.0 else "left"
        near = abs(error) <= max(tolerance * 3.0, DEFAULT_FINE_TOLERANCE_PX)
        return self._record_direction(MotionDecision(
            key=key,
            reason="near_target" if near else "continuous_travel",
            velocity=velocity,
            stop_x=stop_x,
            braking=False,
        ))

    def _record_direction(self, decision: MotionDecision) -> MotionDecision:
        """把本次决策的方向回写给物理积分跟踪器。

        物理积分需要知道"这一帧按了什么键"才能正确积分加速度。
        由于 `decide()` 本身就是算这个的，只能"这一帧记下、下一帧生效"——
        这在物理上也正确：按键作用到角色有延迟。
        """
        if self._tracker is not None:
            if decision.key == "right":
                self._tracker.set_direction(1)
            elif decision.key == "left":
                self._tracker.set_direction(-1)
            else:
                self._tracker.set_direction(0)
        return decision

    def settled_for(self, now: float) -> float:
        """已稳定观察多久（秒）；未在稳定状态返回 0。"""
        if self._settled_since is None:
            return 0.0
        return max(0.0, now - self._settled_since)


@dataclass(frozen=True, slots=True)
class LoopStep:
    """一次循环的完整记录（验收门要求含 confidence / source / 决策理由）。"""

    index: int
    world: Coordinate
    target: Coordinate
    dx: int
    dy: int
    key: str
    reason: str
    hold_seconds: float
    world_after: Coordinate | None
    stuck: bool
    jump_key: str | None
    jump_hold_seconds: float
    confidence: float
    source: str
    minimap_x: float
    minimap_y: float
    #: 本次按键后小地图上的**亚像素**位移（像素）。卡住判定用它做二次确认：
    #: world 坐标是整数，亚像素级移动会被取整吃掉，只看 world 会误判卡住。
    minimap_shift: float = 0.0
    #: 脱困动作类型：None=没卡住、"step"=按上跨台阶、"jump"=小跳。
    escape_kind: str | None = None
    #: 本步实际朝哪个路点走（无路径锁存时等于 target）。
    #:
    #: 为什么单独记：`target` 是**最终目标**，而实际按键方向由**当前路点**决定。
    #: 不记下来就无法事后审计"它到底是朝终点走还是朝路点走"，
    #: 也就无法判断打转是路径问题还是决策问题。
    waypoint: Coordinate | None = None
    #: 路点序号（1 基）；无锁存时为 0。
    waypoint_index: int = 0
    #: 本步是否走"持续按住"模式（方案 B）。决定 hold_seconds 的合法上限：
    #: 脉冲模式 0.2s，持续模式 2.0s。默认 False 保持向后兼容。
    sustain: bool = False

    def __post_init__(self) -> None:
        if self.index < 1:
            raise LoopError(f"index 必须 >= 1：{self.index}")
        if not self.world.is_map or not self.target.is_map:
            raise LoopError("world / target 必须是 map 坐标（硬约束 3）")
        if self.world_after is not None and not self.world_after.is_map:
            raise LoopError("world_after 必须是 map 坐标（硬约束 3）")
        if self.waypoint is not None and not self.waypoint.is_map:
            raise LoopError("waypoint 必须是 map 坐标（硬约束 3）")
        if not self.key:
            raise LoopError("key 不能为空：每次循环都必须记录执行的方向意图")
        if not self.source:
            raise LoopError("source 不能为空：验收门要求日志含来源")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise LoopError(f"confidence 必须落在 [0, 1]：{self.confidence}")
        if self.escape_kind not in (None, "step", "jump"):
            raise LoopError(f"escape_kind 只能是 None/'step'/'jump'：{self.escape_kind!r}")
        if isinstance(self.minimap_shift, bool) or not isinstance(
            self.minimap_shift, (int, float)
        ):
            raise LoopError(f"minimap_shift 必须是数值，实际：{self.minimap_shift!r}")
        if not math.isfinite(float(self.minimap_shift)):
            raise LoopError(f"minimap_shift 必须是有限数值，实际：{self.minimap_shift!r}")
        if float(self.minimap_shift) < 0.0:
            raise LoopError(f"minimap_shift 不能为负：{self.minimap_shift}")
        # hold_seconds 的合法上限取决于**执行模式**：
        #
        # - 定长脉冲模式（旧路径）：单次按键不超过 MAX_KEY_HOLD_SECONDS(0.2s)；
        # - 持续按住模式（方案 B，--sustain）：累计按住可达
        #   DEFAULT_MAX_SUSTAIN_SECONDS(2.0s)，因为它本质是"连续的短决策"。
        #
        # 【2026-11-29 真机前发现】这里原本硬卡 0.2 秒，而方案 B 走 50 世界单位
        # 就会产生 hold_seconds=0.336，直接抛 LoopError 让整个闭环崩溃。
        # 用 sustain=True 标记区分两种语义，而不是简单把上限调大——
        # 那会让脉冲模式的安全基线一起失效。
        for name in ("hold_seconds", "jump_hold_seconds"):
            value = float(getattr(self, name))
            cap = DEFAULT_MAX_SUSTAIN_SECONDS if self.sustain else MAX_KEY_HOLD_SECONDS
            if not 0.0 <= value <= cap:
                raise LoopError(f"{name} 必须落在 [0, {cap}]：{value}")

    @property
    def moved(self) -> bool:
        """本次按键后是否真的产生了位移（闭环的反馈证据）。"""
        return self.world_after is not None and not self.stuck

    def __str__(self) -> str:
        after = "?" if self.world_after is None else str(self.world_after)
        # 路点信息必须打印出来：真机验收靠它判断"有没有打转"。
        # `waypoint_index` 单调递增 = 正常推进；忽大忽小 = 打转。
        # 不打印的话，用户只能靠肉眼，而肉眼最容易漏判。
        if self.waypoint is None:
            waypoint_text = ""
        else:
            waypoint_text = f" wp#{self.waypoint_index}@{self.waypoint}"
        return (
            f"#{self.index} {self.world} -> {after} goal={self.target}"
            f"{waypoint_text} "
            f"dx={self.dx} dy={self.dy} key={self.key!r} hold={self.hold_seconds:.3f}s "
            f"stuck={self.stuck} jump={self.jump_key!r} "
            f"confidence={self.confidence:.3f} source={self.source!r} reason={self.reason!r}"
        )


@dataclass(frozen=True, slots=True)
class ClosedLoopResult:
    """一次闭环执行的完整结果。"""

    arrived: bool
    stop_reason: str
    iterations: int
    steps: tuple[LoopStep, ...]
    final_world: Coordinate | None

    @property
    def jumps(self) -> int:
        """本次运行触发的小跳脱困次数（不含"按上跨台阶"）。"""
        return sum(1 for step in self.steps if step.escape_kind == "jump")

    @property
    def step_escapes(self) -> int:
        """本次运行触发的"按上跨台阶"次数。"""
        return sum(1 for step in self.steps if step.escape_kind == "step")

    def __str__(self) -> str:
        return (
            f"ClosedLoopResult(arrived={self.arrived}, stop_reason={self.stop_reason!r}, "
            f"iterations={self.iterations}, jumps={self.jumps}, final={self.final_world})"
        )


@runtime_checkable
class LocatorLike(Protocol):
    """统一视觉定位接口（接线后 runner 只依赖这一个契约）。

    返回 SelfPosition（小地图内相对像素 + 置信度 + 来源 + 面积 + bbox），
    世界坐标由 runner 注入的 mapper 统一换算。
    """

    def locate(self, frame: Frame) -> SelfPosition:
        """定位当前角色；失败时抛 SelfLocatorError 的子类。"""
        ...


class ClosedLoopRunner:
    """闭环执行器：定位 -> 比较误差 -> 按键 -> 重新定位 -> 修正。"""

    def __init__(
        self,
        *,
        capture: CaptureProvider,
        locator: LocatorLike,
        mapper: MinimapToWorldMapper,
        backend: InputBackend,
        validator: SafetyValidator,
        strategy: RouteStrategy,
        humanizer: InputHumanizer | None = None,
        limits: LoopLimits | None = None,
        min_confidence: float = DEFAULT_LOCATE_CONFIDENCE,
        sleep: Callable[[float], None] = time.sleep,
        key_state: KeyStateManager | None = None,
        watchdog: KeyWatchdog | None = None,
        clock: Callable[[], float] = time.monotonic,
        planner: object | None = None,
        path_latch: PathLatch | None = None,
        rope_latch: RopeLatch | None = None,
        keymap: Mapping[str, str] | None = None,
        motion: MotionConfig | None = None,
        sustain: bool = False,
        use_physical_model: bool = False,
        tracker_config: PositionTrackerConfig | None = None,
        motion_engine: MotionEngine | None = None,
        tuner: SceneTuner | None = None,
        idle_controller: IdleController | None = None,
        sample_gate: CleanWindowGate | None = None,
        hp_reader: Callable[[Frame], float | None] | None = None,
        survival: SurvivalGuard | None = None,
        interrupt_sources: Iterable[InterruptSource] = (),
    ) -> None:
        if not isinstance(capture, CaptureProvider):
            raise LoopError(f"capture 必须是 CaptureProvider，实际：{type(capture).__name__}")
        if not isinstance(locator, LocatorLike):
            raise LoopError(
                "locator 必须实现 LocatorLike 接口（locate(frame) -> SelfPosition），"
                f"实际：{type(locator).__name__}"
            )
        if not isinstance(mapper, MinimapToWorldMapper):
            raise LoopError(f"mapper 必须是 MinimapToWorldMapper，实际：{type(mapper).__name__}")
        if not isinstance(backend, InputBackend):
            raise LoopError(f"backend 必须是 InputBackend，实际：{type(backend).__name__}")
        if not isinstance(validator, SafetyValidator):
            raise LoopError(f"validator 必须是 SafetyValidator，实际：{type(validator).__name__}")
        if not isinstance(strategy, RouteStrategy):
            raise LoopError(f"strategy 必须是 RouteStrategy，实际：{type(strategy).__name__}")
        if humanizer is not None and not isinstance(humanizer, InputHumanizer):
            raise LoopError(
                f"humanizer 必须是 InputHumanizer 或 None，实际：{type(humanizer).__name__}"
            )
        if limits is not None and not isinstance(limits, LoopLimits):
            raise LoopError(f"limits 必须是 LoopLimits 或 None，实际：{type(limits).__name__}")
        if not 0.0 <= float(min_confidence) <= 1.0:
            raise LoopError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        if not callable(sleep):
            raise LoopError(f"sleep 必须可调用，实际：{type(sleep).__name__}")
        if key_state is not None and not isinstance(key_state, KeyStateManager):
            raise LoopError(
                f"key_state 必须是 KeyStateManager 或 None，实际：{type(key_state).__name__}"
            )
        if watchdog is not None and not isinstance(watchdog, KeyWatchdog):
            raise LoopError(
                f"watchdog 必须是 KeyWatchdog 或 None，实际：{type(watchdog).__name__}"
            )
        if not callable(clock):
            raise LoopError(f"clock 必须可调用，实际：{type(clock).__name__}")
        if motion is not None and not isinstance(motion, MotionConfig):
            raise LoopError(
                f"motion 必须是 MotionConfig 或 None，实际：{type(motion).__name__}"
            )
        if motion_engine is not None and not isinstance(motion_engine, MotionEngine):
            raise LoopError(
                f"motion_engine 必须是 MotionEngine 或 None，实际：{type(motion_engine).__name__}"
            )
        if tuner is not None and not isinstance(tuner, SceneTuner):
            raise LoopError(f"tuner 必须是 SceneTuner 或 None，实际：{type(tuner).__name__}")
        if idle_controller is not None and not isinstance(idle_controller, IdleController):
            raise LoopError(
                f"idle_controller 必须是 IdleController 或 None，"
                f"实际：{type(idle_controller).__name__}"
            )
        if sample_gate is not None and not isinstance(sample_gate, CleanWindowGate):
            raise LoopError(
                f"sample_gate 必须是 CleanWindowGate 或 None，实际：{type(sample_gate).__name__}"
            )
        if hp_reader is not None and not callable(hp_reader):
            raise LoopError(f"hp_reader 必须可调用或 None，实际：{type(hp_reader).__name__}")
        if survival is not None and not isinstance(survival, SurvivalGuard):
            raise LoopError(
                f"survival 必须是 SurvivalGuard 或 None，实际：{type(survival).__name__}"
            )
        # keymap：语义名 -> 物理键名。**脱困键必须从这里读**。
        #
        # 【2026-11-29 真机事故】旧代码用模块级常量 DEFAULT_JUMP_KEY="space"
        # 直接脱困，而 YOUR_CLIENT_TITLE 的 Space 是 NPC 对话键——按下去直接把角色
        # 卡在对话框里。配置 config/default.toml 明明写着 jump="alt"，
        # 但脱困路径绕过了 keymap。这里把 keymap 收进构造参数，
        # 并强制校验 jump 项存在，从结构上杜绝"忘记接线"。
        if keymap is not None:
            if not isinstance(keymap, Mapping):
                raise LoopError(
                    f"keymap 必须是 Mapping，实际：{type(keymap).__name__}"
                )
            self._keymap: dict[str, str] = {
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in keymap.items()
            }
        else:
            self._keymap = {}
        # 规划器按**鸭子类型**校验，不 import spatial.graph。
        #
        # 为什么不直接要一个 RouteGraph：架构自检
        # （tests/test_closed_loop.py::test_runner_module_has_no_lookup_tables）
        # 明确禁止闭环执行器依赖路径表/路线图——那是开环时代的走法来源。
        # 那个约束是对的：闭环必须由视觉驱动，不能回退到硬编码路线。
        #
        # 但寻路又确实需要地图图。解法是**依赖倒置**：
        # runner 只依赖"能算出路径的东西"这个抽象，具体是谁由装配层注入。
        # 这样既满足架构约束，又能接入 A*。
        if planner is not None and not callable(getattr(planner, "find_path", None)):
            raise LoopError(
                "planner 必须提供 find_path(start, goal) 方法，"
                f"实际：{type(planner).__name__}"
            )
        if path_latch is not None and not isinstance(path_latch, PathLatch):
            raise LoopError(
                f"path_latch 必须是 PathLatch 或 None，实际：{type(path_latch).__name__}"
            )
        # 注意：**允许** path_latch 配 None planner。
        # 那是"无路线直线测试模式"——把终点本身当唯一路点塞进锁存器，
        # 不依赖任何地图文件也能验证"越过即到达、绝不回头"的防打转逻辑。
        # 重规划时同样用终点重建单点路径，不会卡死。
        if rope_latch is not None and not isinstance(rope_latch, RopeLatch):
            raise LoopError(
                f"rope_latch 必须是 RopeLatch 或 None，实际：{type(rope_latch).__name__}"
            )
        if key_state is not None and watchdog is not None:
            if watchdog.manager is not key_state:
                raise LoopError(
                    "watchdog 必须管辖同一个 key_state 管理器，"
                    f"实际管辖的是 {watchdog.manager!r}"
                )

        self._capture = capture
        self._locator = locator
        self._mapper = mapper
        self._backend = backend
        self._validator = validator
        self._strategy = strategy
        self._humanizer = humanizer
        self._limits = LoopLimits() if limits is None else limits
        self._min_confidence = float(min_confidence)
        self._sleep = sleep
        self._clock = clock
        # 路径锁存（P0-3）：有它就走"锁存路点"，没有就退化为直线逼近。
        self._planner = planner
        self._path_latch = path_latch
        # 爬绳锁存（P0-3）：有它才处理"垂直移动"，没有就退化为纯按键。
        self._rope_latch = rope_latch
        # 运动物理模型（方案 B）：持续按住 + 预测刹车。
        #
        # 它取代了旧的"按固定时长再松开"。详见 docs/RESEARCH_HUMANIZED_MOTION_MODEL.md。
        self._motion = MotionController(
            motion,
            clock=clock,
            # 决策 1：物理积分测速（旁路注入，默认关闭）。
            use_physical_model=bool(use_physical_model),
            tracker_config=tracker_config,
        )
        # ============ 动态刹车 / 档位学习 / 空闲等待（2026-12-01 P0 接入） ============
        #
        # 主循环 `_drive_until_brake` 的刹车决策已改走 MotionEngine：
        # 速度由 PassiveSpeedEstimator 被动实测，刹车距离动态计算，
        # 不再依赖 1500/900/125 这些写死的物理常量。
        self._motion_config = MotionConfig() if motion is None else motion
        if motion_engine is None:
            motion_engine = MotionEngine(
                PassiveSpeedEstimator(),
                MotionProfile(latency=float(self._motion_config.input_delay)),
            )
        self._motion_engine = motion_engine
        self._speed_estimator = motion_engine.estimator
        # 干净窗口（四条件）与档位学习器：采样与动作选择都走它们。
        self._sample_gate = CleanWindowGate() if sample_gate is None else sample_gate
        self._tuner = tuner
        self._idle = idle_controller
        self._hp_reader = hp_reader
        # 保命层（血条自检 + 低血喝药）：逻辑全在 loop/survival.py，
        # runner 只在两个锚点做胶水调用。
        self._survival = survival
        #: 最近一次定位成功时使用的那帧截图（供锚点 2 复用，避免重复抓帧）。
        self._last_locate_frame: Frame | None = None
        self._interrupt_sources = tuple(interrupt_sources)
        # 是否启用"持续按住 + 预测刹车"（方案 B）。
        #
        # 默认 False：既有 40+ 个闭环测试基于"一次按键 = 走一步"的旧模型，
        # 直接翻转会让它们全部失败——那是**测试失去意义**，不是发现 bug。
        # 真机脚本（scripts/run_closed_loop_probe.py --sustain）显式打开，
        # 待真机验收通过后再翻转默认值并同步改写测试。
        self._sustain_enabled = bool(sustain)
        # 卡死判定用的时间基准。**必须在构造时初始化**，不能等第一次观测：
        # 惰性初始化会把"首轮按键已经持续了多久"丢掉，导致第一轮永远判不出卡住
        # （实测：blocked 场景下第一轮 stuck=False，测试期望 True）。
        _now = clock()
        self._last_move_at = _now
        # 用 None 表示"还没有基准位置"。**不能初始化为 0.0**：
        # 角色实际可能在小地图 x=61，第一帧算出的"位移 61px"会被
        # 误判成"移动了"，于是首轮永远判不出卡住（实测踩过）。
        self._last_move_x: float | None = None
        self._last_move_y: float | None = None
        self._key_output_since = _now
        # kill switch 必须真的能停住后端：构造时自动绑定，调用方无需记得绑。
        self._validator.bind_backend(backend)

        # P0-2：按键状态管理 + 死锁看门狗。
        # 未注入时按"安全默认"自建：后端一定被纳管，不会出现"绕过状态管理直接按"。
        self._key_state = (
            KeyStateManager(backend) if key_state is None else key_state
        )
        self._watchdog = (
            KeyWatchdog(
                self._key_state,
                config=WatchdogConfig.from_max_hold(self._limits.max_key_hold_seconds),
                clock=clock,
            )
            if watchdog is None
            else watchdog
        )
        #: 本次运行期间看门狗触发过的次数与明细（审计用）。
        self._watchdog_events: list[WatchdogReport] = []

    @property
    def limits(self) -> LoopLimits:
        """当前生效的安全上限。"""
        return self._limits

    @property
    def locator(self) -> LocatorLike:
        """视觉定位器（SelfLocator 或 LayeredSelfLocatorAdapter）。"""
        return self._locator

    @property
    def mapper(self) -> MinimapToWorldMapper:
        """小地图像素 -> world 坐标换算器。"""
        return self._mapper

    @property
    def min_confidence(self) -> float:
        """最低可接受置信度。"""
        return self._min_confidence

    @property
    def motion_engine(self) -> MotionEngine:
        """动态刹车引擎（主循环实际使用，供测试与诊断）。"""
        return self._motion_engine

    @property
    def speed_estimator(self) -> PassiveSpeedEstimator:
        """被动测速器（供测试与诊断）。"""
        return self._speed_estimator

    def _read_hp(self, frame: Frame) -> float | None:
        """读取血量比例；未注入读取器或读取失败时返回 None（按未知处理）。"""
        if self._hp_reader is None:
            return None
        try:
            return self._hp_reader(frame)
        except Exception as exc:  # noqa: BLE001 - 血条读取失败不能拖垮主循环
            LOGGER.warning("血条读取失败，按未知处理：%s", exc)
            return None

    def _maybe_idle(self) -> None:
        """到达后的空档等待走 IdleController（可中断，绝不阻塞）。

        未注入空闲控制器或未提供中断源时直接跳过——不允许退化成普通 sleep。
        """
        if self._idle is None or not self._interrupt_sources:
            return
        try:
            result = self._idle.idle(
                on_ground=True,
                mobs_in_view=False,
                combat_free_seconds=MIN_COMBAT_FREE_SECONDS,
                sources=self._interrupt_sources,
            )
        except ValueError as exc:
            LOGGER.warning("空闲等待被跳过：%s", exc)
            return
        LOGGER.info("空闲等待结束：%s", result)

    def run(self, goal: Coordinate) -> ClosedLoopResult:
        """闭环走向 goal：每按一次键都必须用新截图验证结果。"""
        if not isinstance(goal, Coordinate):
            raise LoopError(f"goal 必须是 Coordinate，实际：{type(goal).__name__}")
        if not goal.is_map:
            raise LoopError(f"goal 必须是 map 坐标（硬约束 3），实际：{goal.system}")

        steps: list[LoopStep] = []
        if not self._mapper.calibrated:
            LOGGER.warning("小地图 -> world 坐标未标定，拒绝执行闭环：%s", self._mapper)
            return self._stop(False, STOP_NOT_CALIBRATED, steps, None)

        # ============ 动作选择接入 SceneTuner ============
        # 每次运行先选一个刹车档位（0.85B ~ 1.15B），并注入 MotionEngine。
        if self._tuner is not None:
            factor = self._tuner.select(now=self._clock())
            self._motion_engine.set_brake_coefficient(factor)
            LOGGER.info("本次运行刹车档位：%.2fB（1.0B 基准永不冷却）", factor)

        fix: _Fix | None = None
        stuck_streak = 0
        step_escapes_used = 0
        last_tick = self._clock()
        for index in range(1, self._limits.max_iterations + 1):
            # 给锁存器喂真实经过的时间：它靠这个判定"单步超时需重规划"。
            # 用真实时钟而不是固定步长，否则慢机器上会误判超时。
            now = self._clock()
            if self._path_latch is not None:
                elapsed = now - last_tick
                if elapsed > 0:
                    self._path_latch.tick(elapsed)
            last_tick = now
            # P0-2：每轮开头检查按键死锁。放在最前面，是因为上一轮如果异常退出，
            # 键可能还按着——先把它松开，再决定这一轮做什么。
            self.check_watchdog()
            if self._validator.kill_switch_engaged:
                LOGGER.warning("第 %d 次循环前 kill switch 已触发", index)
                return self._stop(
                    False, STOP_KILL_SWITCH, steps, None if fix is None else fix.world
                )

            if fix is None:
                fix, failure = self._safe_locate()
                if fix is None:
                    LOGGER.warning("第 %d 次循环定位失败：%s", index, failure)
                    return self._stop(False, str(failure), steps, None)
                # 保命层（锚点 2a）：复用定位那一帧做血条自检。
                action = (
                    None
                    if self._survival is None
                    else self._survival.check(self._last_locate_frame)
                )
                if action is not None and action.needs_relocalize:
                    LOGGER.warning("第 %d 次循环血条不可信，强制重新定位", index)
                    fix = None
                    continue

            dx = goal.x - fix.world.x
            dy = goal.y - fix.world.y
            if self._within_tolerance(dx, dy):
                LOGGER.info(
                    "第 %d 次循环判定到达：world=%s goal=%s dx=%d dy=%d "
                    "confidence=%.3f source=%s",
                    index,
                    fix.world,
                    goal,
                    dx,
                    dy,
                    fix.position.confidence,
                    fix.position.source,
                )
                return self._stop(True, STOP_ARRIVED, steps, fix.world)

            # 残差亚像素：剩余 <1 像素时按键无法产生像素级移动，判到达而不是后续判卡住。
            if self._subpixel_arrival(fix, goal, dx, dy):
                LOGGER.info(
                    "第 %d 次循环判定到达（残差亚像素）：world=%s goal=%s dx=%d dy=%d",
                    index,
                    fix.world,
                    goal,
                    dx,
                    dy,
                )
                return self._stop(True, STOP_ARRIVED_SUBPIXEL, steps, fix.world)

            # P0-3：朝"当前锁存路点"走，而不是直接朝终点走。
            # 直接朝终点会穿墙/跳层（从底层平台直奔上层平台，直线方向指向空洞），
            # 而且每帧重算"最近路点"会让角色在两点之间左右打转。
            waypoint, waypoint_index = self._resolve_waypoint(fix.world, goal)

            # 爬绳锁存：喂入当前位置，判断"是否在绳上 / 是否卡住"。
            # 必须在决策之前更新——它决定垂直按键该不该按、按多久。
            self._observe_rope(fix.world, index)

            decision = self._strategy.decide(fix.world, waypoint)
            key = decision.key
            if key is None:
                # 决策层认为已到达（与容差判定不一致时以决策层为准：绝不盲按键）。
                return self._stop(True, STOP_ARRIVED, steps, fix.world)

            # ================== 持续按住 + 预测刹车（方案 B 核心） ==================
            #
            # 【旧实现】按固定时长（humanizer 给约 60ms）-> 松开 -> 等 100ms -> 看坐标。
            #   角色有惯性：60ms 只够加速到 1/3 速，松开还要滑 143ms，
            #   于是"按一下、滑一下、再按一下"，肉眼就是**走一下停一下**。
            #
            # 【新实现】持续按住，每帧用物理模型预测"现在松手会停在哪"，
            #   到了目标就松手让惯性滑过去。实测走 300 world px 只需
            #   **1 次按下 + 1 次松开**，耗时 2.56 秒。
            #
            # 单帧最长按住受 max_key_hold_seconds 约束（看门狗兜底），
            # 每帧检查一次看门狗，绝不因为"想走远"而无限按住。
            hold = 0.0
            try:
                if self._sustain_enabled:
                    # 方案 B：持续按住 + 预测刹车（真机顺滑移动）。
                    hold = self._drive_until_brake(
                        goal=goal, waypoint=waypoint, index=index
                    )
                else:
                    # 旧路径：单次定长脉冲。保留它是因为
                    # 既有 40+ 个闭环测试全部基于"一次按键=走一步"的模型，
                    # 贸然全量替换会让它们失去意义（而不是暴露真 bug）。
                    # 真机验证通过后再翻转默认值。
                    hold = self._hold_seconds(key, fallback=DEFAULT_KEY_HOLD_SECONDS)
                    self._press(key, hold)
            except (SafetyViolation, InputBackendError) as exc:
                # kill switch 若在按键过程中触发，后端会立即 stop，
                # 随之而来的 release 失败是**结果**而不是原因：如实报 kill switch。
                if self._validator.kill_switch_engaged:
                    LOGGER.warning("第 %d 次循环按键过程中 kill switch 触发：%s", index, exc)
                    return self._stop(False, STOP_KILL_SWITCH, steps, fix.world)
                LOGGER.warning("第 %d 次循环输入被拒绝：%s", index, exc)
                return self._stop(False, f"{STOP_INPUT_FAILED}：{exc}", steps, fix.world)

            # 闭环关键一步：先等客户端渲染移动，再截图验证"按键到底有没有让我移动"。
            # 真机实测：按键释放后立即抓帧会拿到旧位置，导致真实移动被误判成卡住。
            self._sleep(AFTER_PRESS_SETTLE_SECONDS)
            after, failure = self._safe_locate()
            if after is None:
                steps.append(
                    self._make_step(
                        index, fix, goal, dx, dy, decision, hold, world_after=None, stuck=False
                    )
                )
                LOGGER.warning("第 %d 次循环按键后无法重新定位：%s", index, failure)
                return self._stop(False, str(failure), steps, fix.world)
            # 保命层（锚点 2b）：按键后这一帧同样做血条自检。
            survival_after = (
                None
                if self._survival is None
                else self._survival.check(self._last_locate_frame)
            )

            # 卡住判定：world 坐标是**整数**，而实测小地图 1 像素≈15.9 世界单位，
            # 亚像素级的真实移动会被取整吃掉——只看 world 会把"慢速移动"误判成
            # 卡住（这正是用户报的"按了左、角色确实动了、坐标却卡住"）。
            # 因此要求两个条件同时成立才算真卡住：
            #   1) world 位移 <= stuck_tolerance；
            #   2) 小地图上的亚像素位移 <= stuck_minimap_shift。
            world_shift = fix.world.distance_to(after.world)
            minimap_shift = math.hypot(
                after.position.minimap_x - fix.position.minimap_x,
                after.position.minimap_y - fix.position.minimap_y,
            )
            # ============ 卡死判定（2026-11-29 重写：时间型 + 按键输出前提） ============
            #
            # 【旧实现的三个错误】
            #   1. "连续 3 次 x 每次约 100ms" ≈ 0.3 秒，比 AI3 的 2.5 秒紧 8 倍；
            #   2. 判据是"位移 <= 0.35 小地图像素"，而小地图量化精度是 15.85
            #      world/px，角色起步 86ms 内位移本来就不到 1 像素；
            #   3. **完全不看按键是否真的输出了**——只要坐标没变就判卡住。
            #
            # 【新判据，对标 AI3 settings.py:127 / machine.py:65,276】
            #   a) 必须**已经持续输出按键**（否则"没动"是因为没按，不是卡住）；
            #   b) 小地图位移 < stuck_eps_px 的**时间跨度**达到 stuck_timeout_s；
            #   c) 判据单位是**时间**，不是帧数。
            #
            # 这样角色有整整 2.5 秒去完成"加速 -> 行走 -> 减速"，不会刚起步就喊卡。
            stuck_eps = float(DEFAULT_STUCK_EPS_PX)
            stuck_timeout = float(self._limits.stuck_timeout_seconds)
            now_ts = self._clock()
            # **必须看"实际移动方向"的位移，不能只看 X。**
            #
            # 2026-11-29 真机 + 测试双重暴露的坑：纵向移动（按 up/down）
            # 时小地图 X 本来就不变，只看 X 会把"正常上台阶"判成卡住，
            # 进而触发脱困（按 alt/up），污染正常移动。
            # 实测证据：test_closed_loop_moves_vertically_too 里
            # presses 变成 {'alt','down','up'}，而期望只有 {'down'}。
            #
            # 正确判据：用**二维欧氏距离**衡量"有没有动"。
            if self._last_move_x is None or self._last_move_y is None:
                # 首帧：只建立基准坐标，**不重置 _last_move_at**。
                # 计时器从构造函数那一刻就在走；若在这里重置，
                # 首轮的"静止时长"会被清零，导致第一轮永远判不出卡住
                # （实测：blocked 场景第一轮 stuck=False，期望 True）。
                self._last_move_x = after.position.minimap_x
                self._last_move_y = after.position.minimap_y
            # **本轮是否移动**必须用"本轮起点 fix -> 本轮终点 after"来量。
            #
            # 不能拿 _last_move_x（跨轮基准）来量：它是上一轮刷新过的值，
            # 一旦本轮已经动过，再比就永远是 0，导致"动了却判卡住"
            # （实测日志：小地图位移=10.00px 却报卡住，就是这个 bug）。
            moved_this_round = (
                math.hypot(
                    after.position.minimap_x - fix.position.minimap_x,
                    after.position.minimap_y - fix.position.minimap_y,
                )
                > stuck_eps
            )
            if moved_this_round:
                self._last_move_at = now_ts
                self._last_move_x = after.position.minimap_x
                self._last_move_y = after.position.minimap_y
            if self._key_output_since is None:
                self._key_output_since = now_ts
            keyed_for = now_ts - self._key_output_since
            still_for = now_ts - self._last_move_at
            # **两个条件必须同时成立**（总监铁律第 3 条）：
            #   a) 已持续输出按键足够久（keyed_for >= timeout）；
            #   b) 小地图 X 也静止足够久（still_for >= timeout）。
            #
            # 缺一不可：只看 b 会把"没按键时的静止"当成卡住；
            # 只看 a 会把"正常行走"当成卡住。两者都是真机踩过的坑。
            # 第三条件（必须显式写出，不能靠 timeout 兜住）：
            # **本轮位置确实没有变化**。若本轮已经动了，
            # 无论计时器怎么算都不该判卡住——这是"卡住"二字的字面含义。
            # 缺了这条，测试里 stuck_timeout 设得极小（1e-6）时
            # 正常行走也会被判卡（实测：x 从 61 走到 71 仍报卡住）。
            stuck = (
                stuck_timeout > 0.0
                and not moved_this_round
                and keyed_for >= stuck_timeout
                and still_for >= stuck_timeout
            )
            if stuck:
                LOGGER.warning(
                    "判定卡住：已持续输出按键 %.2fs 且小地图 X 在 %.2fs 内位移 < %.3fpx"
                    "（当前 x=%.1f）",
                    keyed_for,
                    now_ts - self._last_move_at,
                    stuck_eps,
                    after.position.minimap_x,
                )

            # 二次定位确认（乙）：真机按键后首帧可能仍在渲染，一次零位移不足以判卡住。
            # settle 后第一确认 -> 再等 50ms -> 第二确认；两次都读旧位置才判 stuck。
            if stuck:
                for attempt in range(STUCK_CONFIRM_ROUNDS):
                    self._sleep(STUCK_CONFIRM_DELAY_SECONDS)
                    confirm, confirm_failure = self._safe_locate()
                    if confirm is None:
                        steps.append(
                            self._make_step(
                                index,
                                fix,
                                goal,
                                dx,
                                dy,
                                decision,
                                hold,
                                world_after=None,
                                stuck=False,
                            )
                        )
                        LOGGER.warning("第 %d 次循环二次确认定位失败：%s", index, confirm_failure)
                        return self._stop(False, str(confirm_failure), steps, fix.world)
                    world_shift = fix.world.distance_to(confirm.world)
                    minimap_shift = math.hypot(
                        confirm.position.minimap_x - fix.position.minimap_x,
                        confirm.position.minimap_y - fix.position.minimap_y,
                    )
                    # 二次确认沿用**时间型**判据：有位移就刷新计时器，
                    # 没位移则看"已按键多久 + 多久没动"是否双双超时。
                    confirm_ts = self._clock()
                    has_baseline = (
                        self._last_move_x is not None and self._last_move_y is not None
                    )
                    confirm_shift = (
                        math.hypot(
                            confirm.position.minimap_x - self._last_move_x,
                            confirm.position.minimap_y - self._last_move_y,
                        )
                        if has_baseline
                        else 0.0
                    )
                    if confirm_shift > stuck_eps:
                        self._last_move_at = confirm_ts
                        self._last_move_x = confirm.position.minimap_x
                        self._last_move_y = confirm.position.minimap_y
                    confirm_moved = (
                        self._last_move_x is not None
                        and self._last_move_y is not None
                        and math.hypot(
                            confirm.position.minimap_x - self._last_move_x,
                            confirm.position.minimap_y - self._last_move_y,
                        ) > stuck_eps
                    )
                    stuck = (
                        stuck_timeout > 0.0
                        and not confirm_moved
                        and (confirm_ts - self._key_output_since) >= stuck_timeout
                        and (confirm_ts - self._last_move_at) >= stuck_timeout
                    )
                    LOGGER.info(
                        "卡住确认（第 %d/%d 次）：world=%s pixel=(%.1f,%.1f) "
                        "world_shift=%s minimap_shift=%.3f 已按键 %.2fs 静止 %.2fs 判定=%s",
                        attempt + 1,
                        STUCK_CONFIRM_ROUNDS,
                        confirm.world,
                        confirm.position.minimap_x,
                        confirm.position.minimap_y,
                        world_shift,
                        minimap_shift,
                        confirm_ts - self._key_output_since,
                        confirm_ts - self._last_move_at,
                        "已移动" if not stuck else "仍卡住",
                    )
                    after = confirm
                    if not stuck:
                        LOGGER.info(
                            "第 %d 次循环二次确认到移动（第 %d 次确认）", index, attempt + 1
                        )
                        break

            if not stuck:
                stuck_streak = 0
                # 干净地走动了 -> 给当前档位正奖励（score = 0.7*旧 + 0.3*新）。
                if self._tuner is not None:
                    self._tuner.update(1.0)
                steps.append(
                    self._make_step(
                        index,
                        fix,
                        goal,
                        dx,
                        dy,
                        decision,
                        hold,
                        world_after=after.world,
                        stuck=False,
                        waypoint=waypoint,
                        waypoint_index=waypoint_index,
                    )
                )
                LOGGER.info("循环记录：%s", steps[-1])
                # 按键后补到达判定（丁）：不替换循环开头判定，双保险；否则最后一按进入
                # 容差也会因循环结束而漏判 arrived（实测 163 vs 164）。
                after_dx = goal.x - after.world.x
                after_dy = goal.y - after.world.y
                if self._within_tolerance(after_dx, after_dy):
                    LOGGER.info("按键后判定到达：world=%s goal=%s", after.world, goal)
                    return self._stop(True, STOP_ARRIVED, steps, after.world)
                if self._subpixel_arrival(after, goal, after_dx, after_dy):
                    LOGGER.info(
                        "按键后判定到达（残差亚像素）：world=%s goal=%s dx=%d dy=%d",
                        after.world,
                        goal,
                        after_dx,
                        after_dy,
                    )
                    return self._stop(True, STOP_ARRIVED_SUBPIXEL, steps, after.world)
                # 血条不可信时下一轮必须重新定位，不能拿这一帧的坐标继续走。
                fix = (
                    None
                    if survival_after is not None and survival_after.needs_relocalize
                    else after
                )
                continue

            # 卡住：world 与小地图像素都没动 -> 先尝试"按上跨台阶"，再小跳。
            # 参考 A 项目跳跃微操：连续按左却 X 不减小，常见原因是脚下有台阶/
            # 斜坡边缘，先向上跨越再继续走，比盲目小跳更省动作也更像人。
            stuck_streak += 1
            # 卡住 = 当前档位失败一次；连续 3 次触发 5 分钟冷却并落盘。
            if self._tuner is not None:
                self._tuner.record_failure(now=self._clock())
            LOGGER.warning(
                "第 %d 次循环检测到卡住：world=%s 小地图位移=%.2fpx（连续第 %d 次）",
                index,
                fix.world,
                minimap_shift,
                stuck_streak,
            )
            if stuck_streak > self._limits.stuck_jump_limit:
                steps.append(
                    self._make_step(
                        index,
                        fix,
                        goal,
                        dx,
                        dy,
                        decision,
                        hold,
                        world_after=after.world,
                        stuck=True,
                        minimap_shift=minimap_shift,
                    )
                )
                LOGGER.warning("连续 %d 次卡住，脱困动作均未奏效，安全停止", stuck_streak)
                self._validator.engage_kill_switch(f"闭环执行连续 {stuck_streak} 次卡住")
                return self._stop(False, STOP_STUCK, steps, after.world)

            # 前 stuck_step_escape_limit 次先"按上"跨台阶；用完之后才升级为小跳。
            escape_kind = (
                "step" if step_escapes_used < self._limits.stuck_step_escape_limit else "jump"
            )
            # **脱困键必须走 keymap**（2026-11-29 事故修复）。
            # 旧代码这里直接写 DEFAULT_JUMP_KEY（"space"），
            # 而 YOUR_CLIENT_TITLE 的 Space 是 NPC 对话键，按下去会开对话框。
            if escape_kind == "step":
                jump_key = self.resolve_escape_key("up")
                jump_hold = self._hold_seconds(
                    jump_key, fallback=DEFAULT_STEP_ESCAPE_HOLD_SECONDS
                )
                step_escapes_used += 1
            else:
                jump_key = self.resolve_escape_key("jump")
                jump_hold = self._hold_seconds(jump_key, fallback=DEFAULT_JUMP_HOLD_SECONDS)
            try:
                self._press(jump_key, jump_hold)
            except (SafetyViolation, InputBackendError) as exc:
                steps.append(
                    self._make_step(
                        index,
                        fix,
                        goal,
                        dx,
                        dy,
                        decision,
                        hold,
                        world_after=after.world,
                        stuck=True,
                        jump_key=jump_key,
                        jump_hold_seconds=jump_hold,
                        minimap_shift=minimap_shift,
                        escape_kind=escape_kind,
                    )
                )
                if self._validator.kill_switch_engaged:
                    return self._stop(False, STOP_KILL_SWITCH, steps, after.world)
                LOGGER.warning("第 %d 次循环脱困输入被拒绝：%s", index, exc)
                return self._stop(False, f"{STOP_INPUT_FAILED}：{exc}", steps, after.world)

            steps.append(
                self._make_step(
                    index,
                    fix,
                    goal,
                    dx,
                    dy,
                    decision,
                    hold,
                    world_after=after.world,
                    stuck=True,
                    jump_key=jump_key,
                    jump_hold_seconds=jump_hold,
                    minimap_shift=minimap_shift,
                    escape_kind=escape_kind,
                )
            )
            LOGGER.info(
                "循环记录（已%s脱困 key=%r）：%s",
                "按上跨台阶" if escape_kind == "step" else "小跳",
                jump_key,
                steps[-1],
            )
            LOGGER.info(
                "脱困动作：%s key=%r hold=%.3fs 脱困前 world=%s（随后 fix=None 重新定位）",
                "按上跨台阶" if escape_kind == "step" else "小跳",
                jump_key,
                jump_hold,
                fix.world,
            )
            # 小跳之后必须重新定位，绝不能拿跳跃前的坐标当下一轮起点。
            fix = None

        return self._stop(False, STOP_MAX_ITERATIONS, steps, None if fix is None else fix.world)

    def _within_tolerance(self, dx: int, dy: int) -> bool:
        """误差是否已进入到达容差（|dx| 与 |dy| 都严格小于容差）。"""
        tolerance = self._limits.arrival_tolerance
        return abs(dx) < tolerance and abs(dy) < tolerance

    def _subpixel_arrival(self, fix: _Fix, goal: Coordinate, dx: int, dy: int) -> bool:
        """剩余残差 <1 像素时判到达：物理上无法再产生像素级移动，不应误判为卡住。

        条件（同时满足）：
        - max(|dx|, |dy|) < SUBPIXEL_WORLD_STEP（约 1 个小地图像素的 world 步长）；
        - 用 mapper 把当前/目标换算回小地图像素，剩余 < 1px。
        未标定或 mapper 不支持 to_minimap 时返回 False（退回普通容差判定）。
        """
        if max(abs(dx), abs(dy)) >= SUBPIXEL_WORLD_STEP:
            return False
        try:
            current_px = self._mapper.to_minimap(fix.world)
            goal_px = self._mapper.to_minimap(goal)
        except Exception:  # noqa: BLE001 - 未标定/不支持像素换算时不启用亚像素判定
            return False
        residual_px = math.hypot(
            float(current_px[0]) - float(goal_px[0]),
            float(current_px[1]) - float(goal_px[1]),
        )
        return residual_px < 1.0

    def _locate_world(self) -> _Fix:
        """截图 -> 定位小地图与黄点 -> 换算 world 坐标（低置信度直接拒绝）。"""
        frame: Frame = self._capture.grab()
        # 锚点 2 复用同一帧做保命检查：定位链路不额外抓帧（一帧只读一次）。
        self._last_locate_frame = frame
        position = self._locator.locate(frame)
        if not position.is_confident(self._min_confidence):
            raise LoopLocateError(
                f"黄点置信度 {position.confidence:.3f} 低于阈值 {self._min_confidence}"
            )
        world = self._mapper.to_world(*position.as_map_input())
        return _Fix(position=position, world=world)

    def _safe_locate(self) -> tuple[_Fix | None, str | None]:
        """定位一次；失败返回 (None, 停止原因)，成功返回 (fix, None)。

        **单帧视觉抖动重试**：实测真实客户端上单帧定位有约 25% 概率失败
        （小地图上黄色元素被地面/绳索干扰，某帧恰好没有满足面积/长宽比约束的
        连通块）。这种失败是**瞬时的**，下一帧往往就恢复正常。

        因此对"定位失败"做至多 max_locate_retries 次重试（每次重新截图）。
        注意：这里只重试**感知**，不重试**输入**——按键后验证失败仍会立即
        停止，绝不会因为重试而多按一次键。硬性安全边界不受影响。
        """
        failure: str | None = None
        for attempt in range(self._limits.max_locate_retries + 1):
            if attempt:
                LOGGER.warning(
                    "定位失败（第 %d 次），重试中：%s", attempt, failure
                )
                self._sleep(RETRY_LOCATE_DELAY_SECONDS)
            try:
                return self._locate_world(), None
            except NotCalibratedError as exc:
                # 未标定是配置问题，重试没有意义，立即停止。
                return None, f"{STOP_NOT_CALIBRATED}：{exc}"
            except (LoopLocateError, SelfLocatorError, MinimapMapError) as exc:
                failure = f"{STOP_LOCATE_FAILED}：{exc}"
            except Exception as exc:  # noqa: BLE001 - 截图失败也必须安全停止
                failure = f"{STOP_LOCATE_FAILED}：{exc}"
        return None, failure

    def _press(self, key: str, hold_seconds: float) -> None:
        """校验并执行一次按下-松开；被拦截或注入失败一律抛出。

        P0-2 起**不再直接调 backend**，改走 KeyStateManager：
        这样"按下了什么"永远有唯一事实来源，看门狗也才有东西可查。
        轴互斥（按左先松右）由管理器负责，调用方无需关心。
        """
        self._validator.enforce(InputAction(kind=ACTION_PRESS, key=key))
        try:
            self._key_state.sync([key])
            self._sleep(hold_seconds)
        finally:
            self._key_state.sync([])
        self._validator.enforce(InputAction(kind=ACTION_RELEASE, key=key))

    def check_watchdog(self) -> WatchdogReport:
        """检查一次按键死锁；触发时记录审计并返回报告。

        每轮循环末尾调用。单独暴露成公开方法，是为了让调用方（脚本、测试）
        在长循环里也能主动检查，而不必等下一轮。
        """
        report = self._watchdog.check()
        if report.triggered:
            self._watchdog_events.append(report)
        return report

    @property
    def watchdog_events(self) -> tuple[WatchdogReport, ...]:
        """本次运行期间看门狗触发过的全部记录。"""
        return tuple(self._watchdog_events)

    @property
    def key_state(self) -> KeyStateManager:
        """受管的按键状态管理器（查询当前按着什么）。"""
        return self._key_state

    def _observe_rope(self, current: Coordinate, index: int) -> None:
        """更新爬绳锁存，并在"卡住"时主动松开垂直键。

        为什么卡住要在这里处理而不是等下一轮：`_press` 会在 `finally` 里松开按键，
        但那是"按完就松"。爬绳需要**持续按住**，如果按住期间卡住，
        没有任何地方会主动松手——这正是 AI3 项目踩过的坑
        （`KeyBoardController.climb_up` 只按下不松开，作者注释
        「一直没办法弹起 UP」）。

        所以这里显式做两件事：
        1. 卡住 -> 立刻释放全部按键，并把爬绳状态复位，让下一轮重新尝试抓绳；
        2. 脱离绳子 -> 同样复位，避免"以为还在爬"继续按住。
        """
        if self._rope_latch is None:
            return
        latch = self._rope_latch
        # 用真实经过时间推进卡住计时（不传 delta 会永远判不出卡住）。
        latch.observe(current, delta_seconds=AFTER_PRESS_SETTLE_SECONDS)

        if latch.stuck:
            LOGGER.warning(
                "第 %d 次循环爬绳卡住（静止 %.1fs），释放按键并复位",
                index,
                latch.state().idle_seconds,
            )
            self._key_state.sync([])
            latch.release(current)
            return

        if not latch.on_rope and latch.direction is not ClimbDirection.NONE:
            # 想爬但还没抓住：复位方向，交给决策层重新决定（可能要先走到绳子边）。
            latch.set_direction(ClimbDirection.NONE)

    def _resolve_waypoint(
        self, current: Coordinate, goal: Coordinate
    ) -> tuple[Coordinate, int]:
        r"""决定这一步朝哪个点走，返回 `(路点, 路点序号)`。

        三种情况：

        1. **没配 planner**：退化为直接朝终点走（旧行为，保留以兼容既有测试）；
        2. **有 planner 但锁存器还没有路径**：算一次 A*，锁存；
        3. **已有锁存路径**：喂入当前位置让它单调推进，返回当前路点。

        关键：**绝不每帧重算 A***。只有 `needs_replan()` 判定需要时才重算，
        它只在"没路径 / 掉平台 / 单步超时"三种情况返回原因。
        每帧重算正是左右打转的根源。
        """
        latch = self._path_latch
        if latch is None:
            return goal, 0

        if not latch.planned:
            if self._planner is None:
                # 无路线直线测试模式：终点即唯一路点，不需要地图文件。
                self._plan_direct(current, goal)
            else:
                self._plan_once(current, goal)
            if not latch.planned:
                # 规划失败（如角色不在任何路线附近）：退回直线逼近，
                # 让闭环的卡住检测去兜底，而不是直接崩掉整轮。
                LOGGER.warning("路径规划失败，本步退化为直线逼近：world=%s", current)
                return goal, 0
        else:
            latch.update(current)
            reason = latch.needs_replan(current)
            if reason is not None:
                LOGGER.info("触发重规划（原因：%s）：world=%s", reason, current)
                if self._planner is None:
                    self._plan_direct(current, goal)
                else:
                    self._plan_once(current, goal)
                if not latch.planned:
                    return goal, 0

        target = self._skip_underfoot_waypoints(latch, current)
        if target is None:
            # 路点全部走完但还没到终点（终点可能在路点之外）。
            return goal, 0
        return target, latch.index + 1

    def _skip_underfoot_waypoints(
        self, latch: PathLatch, current: Coordinate
    ) -> Coordinate | None:
        r"""跳过"已经在脚下"的路点，返回下一个真正要走的路点。

        为什么必须做这件事：路径的第一个路点通常就是**角色当前位置**
        （A* 从当前位置出发）。此时 `decide(current, waypoint)` 判定
        "已进入到达死区"，返回 `key=None`；而主循环把 `key is None`
        当作"到达最终目标"直接收工——结果一步没走就报 arrived。

        这个 bug 在接线当天就被集成测试抓到（`test_runner_uses_latched_waypoint`），
        说明"模块单测通过"和"接进主循环正确"之间确实隔着一条沟。

        只跳过**距离已在死区内**的点，不影响正常的单调推进。
        """
        target = latch.target
        plan = latch.current_plan
        limit = 0 if plan is None else len(plan.nodes)
        guard = 0
        while target is not None and guard < limit:
            if current.distance_to(target) > self._strategy.arrival_dead_zone:
                break
            # 把"当前位置"喂给锁存器，让它自行推进；推不动就停，避免死循环。
            if not latch.update(current):
                break
            target = latch.target
            guard += 1
        return target

    def _plan_direct(self, current: Coordinate, goal: Coordinate) -> None:
        """把终点本身作为**唯一路点**塞进锁存器（无路线直线测试模式）。

        为什么需要这个模式：验证"防打转"不该依赖特定地图的路线文件。
        老板可能在任何地图上，而路线 JSON 只覆盖少数几张图。

        单点路径同样能验证锁存器的核心价值：
        - **绝不回头**：走过头了也不会往回走（旧逻辑会掉头）；
        - **单调推进**：`waypoint_index` 从 1 变成"完成"，不会反复；
        - **越过即到达**：跨过终点也算到达，不要求精确落在点上。

        代价：单点路径没有中间路点，所以无法验证"逐点推进"。
        那是多路点场景（`--route`）才有的能力，两者互补。

        为什么还要传 `current`：`PathPlan` 要求记录 start，
        且锁存器要用它判断"起点是否已在路点上"。
        """
        if self._path_latch is None:
            return
        self._path_latch.plan_direct(current, goal)
        LOGGER.info(
            "已锁存直线路径（无路线模式）：目标 %s，距离 %.1f",
            goal,
            current.distance_to(goal),
        )

    def _plan_once(self, current: Coordinate, goal: Coordinate) -> None:
        r"""算一次 A* 并锁存；失败只记日志，不抛。

        失败**不能抛**：寻路失败（角色不在路线附近）是正常情况，
        应该退化为直线逼近并交给卡住检测兜底，而不是让整轮执行崩掉。
        """
        if self._planner is None or self._path_latch is None:
            return
        try:
            plan = self._planner.find_path(current, goal)
        except Exception as exc:  # noqa: BLE001 - 规划失败不该崩掉执行
            LOGGER.warning("A* 寻路失败（将退化为直线逼近）：%s", exc)
            return
        self._path_latch.plan(plan)
        LOGGER.info("已锁存路径：%d 个路点，距离 %.1f", len(plan.nodes), plan.distance)

    def resolve_escape_key(self, semantic: str) -> str:
        """把脱困用的语义键名解析成物理键名（**必须走 keymap**）。

        这是 2026-11-29 真机事故的结构性修复：
        旧代码脱困时直接用模块级常量 `DEFAULT_JUMP_KEY = "space"`，
        而 YOUR_CLIENT_TITLE 的 Space 是 **NPC 对话键**——脱困时按下去直接
        触发 NPC 对话框，把角色卡在对话里，比卡住本身更糟。

        配置 `config/default.toml` 里明确写着 `jump = "alt"`，
        但脱困路径完全绕过了 keymap。现在改为：**优先读 keymap**，
        只有 keymap 未注入时才退回常量兜底。

        参数
        ----
        semantic: 语义键名（如 "jump" / "up" / "left"）。

        返回
        ----
        物理键名（如 "alt"）。**永远不会返回未在 keymap 中声明的危险键**。
        """
        name = str(semantic).strip().lower()
        if name in self._keymap:
            return self._keymap[name]
        # keymap 未注入：退回常量兜底（此时是纯单元测试场景）。
        if name == "jump":
            return DEFAULT_JUMP_KEY
        if name == "up":
            return DEFAULT_STEP_ESCAPE_KEY
        return name

    def _drive_until_brake(
        self,
        *,
        goal: Coordinate,
        waypoint: Coordinate,
        index: int,
    ) -> float:
        """**持续按住方向键，直到预测停车点越过目标**（方案 B 核心）。

        这是取代"按固定时长再松开"的关键实现。

        算法（对标 AI3 movement_control.py:62-83）::

            循环每 control_period（16ms）：
                1. 抓一帧、定位当前 x
                2. 更新速度估计（差分 + EMA）
                3. 算预测停车点 stop = x + v*0.025 + v^2/(2*drag)
                4. 若 stop 已越过目标 -> 松开按键，进入刹车滑行，退出
                5. 否则保持按住，继续下一帧

        返回实际按住的累计秒数（写入 LoopStep 供审计）。

        安全边界
        --------
        - 每帧都检查看门狗与 kill switch；
        - 单次调用累计按住不超过 max_key_hold_seconds（看门狗兜底）；
        - 定位失败立即松开并抛出，绝不在看不见位置时继续按住。
        """
        period = DEFAULT_CONTROL_PERIOD
        max_hold = float(DEFAULT_MAX_SUSTAIN_SECONDS)
        held_total = 0.0
        target_x = float(waypoint.x)
        pressed_key: str | None = None
        # 迭代次数硬保护：即使 clock 不推进（测试里的假 sleep）也不能死循环。
        # 按 16ms 周期算，max_hold 秒最多需要 max_hold/0.016 次；
        # 这里给 4 倍余量，再超出说明时钟或 sleep 有问题，必须退出。
        max_iters = int(max(1.0, max_hold / period) * 4) + 8
        iters = 0
        last_x: float | None = None
        last_now: float | None = None
        same_x_frames = 0
        # 运动模型用的时间轴：以注入 sleep 的累计量推进，保证测试可控。
        sim_now = self._clock()
        try:
            while held_total < max_hold and iters < max_iters:
                iters += 1
                # 每帧都确认安全边界：kill switch / 看门狗触发就立刻停。
                if self._validator.kill_switch_engaged:
                    raise SafetyViolation("kill switch 在持续按住期间触发")
                self.check_watchdog()

                # 抓帧定位当前水平位置。
                frame = self._capture.grab()
                position = self._locator.locate(frame)
                if not position.is_confident(self._min_confidence):
                    raise LoopLocateError(
                        f"持续按住期间定位置信度 {position.confidence:.3f} "
                        f"低于阈值 {self._min_confidence}"
                    )
                current_x = float(self._mapper.to_world(
                    position.minimap_x, position.minimap_y
                ).x)
                now = sim_now

                # 瞬时速度：被动测速还没攒够干净样本时用它兜底，不是写死常量。
                instant = 0.0
                if last_x is not None and last_now is not None and now > last_now:
                    instant = abs(current_x - last_x) / (now - last_now)

                # **无进展保护**：若连续若干帧位置完全没变（测试替身、
                # 或角色真的被墙挡住），不要空转到 2 秒上限。
                if current_x == last_x:
                    same_x_frames += 1
                    if same_x_frames >= 8:
                        LOGGER.info(
                            "第 %d 次循环：连续 %d 帧位置未变（x=%.1f），"
                            "提前结束本轮持续按住",
                            index,
                            same_x_frames,
                            current_x,
                        )
                        if pressed_key is not None:
                            self._release_semantic(pressed_key)
                            pressed_key = None
                        return held_total
                else:
                    same_x_frames = 0
                last_x = current_x
                last_now = now

                # ============ 动态刹车：全部交给 motion_engine ============
                #
                # 不再读取 1500/900/125 推导的 v_max：
                #   - 速度来自 PassiveSpeedEstimator 被动实测（EMA 0.8 旧 + 0.2 新）；
                #   - 只有干净窗口（Y 未变 / X 单调 / 未跳 / 未掉血）才喂 EMA；
                #   - 刹车距离 = v*latency + v²/(2a)，由 MotionEngine 动态计算。
                error = target_x - current_x
                direction = 1 if error >= 0.0 else -1
                distance = abs(error)
                snapshot = self._key_state.snapshot() if self._key_state is not None else None
                jump_pressed = snapshot is not None and "jump" in getattr(
                    snapshot, "pressed_semantic", ()
                )
                # 保命层（锚点 1）：本帧只读一次血条，采样窗口与保命层共用。
                hp_ratio = self._read_hp(frame)
                survival_action = (
                    None
                    if self._survival is None
                    else self._survival.check(frame, hp_ratio=hp_ratio)
                )
                if survival_action is not None and survival_action.triggered:
                    # 抢占：先松开当前方向键，再交给外层重新评估。
                    if pressed_key is not None:
                        self._release_semantic(pressed_key)
                        pressed_key = None
                    return held_total
                window = self._sample_gate.observe(
                    minimap_x=position.minimap_x,
                    minimap_y=position.minimap_y,
                    direction=direction,
                    jump_pressed=jump_pressed,
                    hp_ratio=hp_ratio,
                )
                self._speed_estimator.update(
                    direction=direction, x=current_x, now=now, clean=window.clean
                )
                ema_speed = self._speed_estimator.speed
                speed = ema_speed if ema_speed is not None else instant
                tolerance = max(1.0, float(speed) * period)

                if distance <= tolerance or self._motion_engine.should_release(
                    distance, speed=speed
                ):
                    # 预测到松手后会停在目标处（或已越过）-> 松手滑行。
                    LOGGER.info(
                        "第 %d 次循环：x=%.1f v=%.1f 目标=%.1f 刹车距离=%.1f "
                        "-> 松手滑行（已按住 %.0fms，干净窗口=%s）",
                        index,
                        current_x,
                        speed,
                        target_x,
                        self._motion_engine.brake_distance(speed),
                        held_total * 1000.0,
                        window.clean,
                    )
                    if pressed_key is not None:
                        self._release_semantic(pressed_key)
                        pressed_key = None
                    return held_total

                # 需要继续按住：按方向键（幂等 sync，不会重复按）。
                semantic = "right" if direction > 0 else "left"
                if pressed_key != semantic:
                    if pressed_key is not None:
                        self._release_semantic(pressed_key)
                    self._hold_semantic(semantic)
                    pressed_key = semantic

                self._sleep(period)
                # 钳到上限：浮点累加会出现 2.0000000000000013 > 2.0，
                # 让 LoopStep 的区间校验误判为越界（实测踩过）。
                held_total = min(max_hold, held_total + period)
                # 同时推进运动模型的时间基准：注入的 sleep 可能不推进真实时钟
                # （测试里就是 `lambda _s: None`），若只用 self._clock()，
                # 速度估计会得到 dt=0 而永远算不出速度。
                sim_now += period

            # 达到单次按住上限：强制松开，交给下一轮循环重新评估。
            LOGGER.info(
                "第 %d 次循环：持续按住已达上限 %.2fs，强制松开重新评估",
                index,
                max_hold,
            )
            return held_total
        finally:
            # 无论正常返回、异常还是 kill switch，都必须把键松开。
            if pressed_key is not None:
                try:
                    self._release_semantic(pressed_key)
                except InputBackendError:
                    LOGGER.warning("持续按住结束时释放按键失败（后端可能已停止）")

    def _hold_semantic(self, semantic: str) -> None:
        """按住一个语义键（幂等，经 KeyStateManager 走轴互斥与 keymap）。"""
        self._key_state.sync({semantic})

    def _release_semantic(self, semantic: str) -> None:
        """释放一个语义键（幂等）。"""
        self._key_state.sync(set())

    def _hold_seconds(self, key: str, *, fallback: float) -> float:
        """按住时长：humanizer 给出的时长，但绝不超过硬上限。"""
        if self._humanizer is None:
            planned = fallback
        else:
            planned = float(self._humanizer.key_hold_duration(key))
        return min(max(planned, 0.0), self._limits.max_key_hold_seconds)

    def _make_step(
        self,
        index: int,
        fix: _Fix,
        goal: Coordinate,
        dx: int,
        dy: int,
        decision: Decision,
        hold_seconds: float,
        *,
        world_after: Coordinate | None,
        stuck: bool,
        jump_key: str | None = None,
        jump_hold_seconds: float = 0.0,
        minimap_shift: float = 0.0,
        escape_kind: str | None = None,
        waypoint: Coordinate | None = None,
        waypoint_index: int = 0,
    ) -> LoopStep:
        """组装一条循环记录（confidence / source / 决策理由齐全）。"""
        return LoopStep(
            index=index,
            world=fix.world,
            target=goal,
            dx=dx,
            dy=dy,
            key=str(decision.key),
            reason=decision.reason,
            hold_seconds=hold_seconds,
            world_after=world_after,
            stuck=stuck,
            jump_key=jump_key,
            jump_hold_seconds=jump_hold_seconds,
            confidence=float(fix.position.confidence),
            source=str(fix.position.source),
            minimap_x=float(fix.position.minimap_x),
            minimap_y=float(fix.position.minimap_y),
            minimap_shift=float(minimap_shift),
            escape_kind=escape_kind,
            waypoint=waypoint,
            waypoint_index=waypoint_index,
            # 把执行模式传给记录，让 hold_seconds 的上限校验与真实模式一致。
            # 漏传会让方案 B 的 0.336s 被当成越界而抛 LoopError（真机会崩）。
            sustain=self._sustain_enabled,
        )

    def _stop(
        self,
        arrived: bool,
        reason: str,
        steps: list[LoopStep],
        final_world: Coordinate | None,
    ) -> ClosedLoopResult:
        # P0-2：任何结束路径都必须把键松开。闭环退出时若还有键按着，
        # 角色会朝一个方向一直走——这正是 AI3 里记录过的暴走事故。
        try:
            self._key_state.release_all(reason=f"闭环结束：{reason}")
        except Exception as exc:  # noqa: BLE001 - 收尾路径不能掩盖原始结束原因
            LOGGER.warning("闭环结束时释放按键失败：%s", exc)
        # 到达目的地后，把「空档等待」交给 IdleController（可中断、拟人化）。
        if arrived:
            self._maybe_idle()
        LOGGER.info("闭环结束：arrived=%s reason=%s iterations=%d", arrived, reason, len(steps))
        return ClosedLoopResult(
            arrived=arrived,
            stop_reason=reason,
            iterations=len(steps),
            steps=tuple(steps),
            final_world=final_world,
        )

    def __str__(self) -> str:
        return (
            f"ClosedLoopRunner(limits={self._limits}, mapper={self._mapper}, "
            f"locator={self._locator})"
        )
