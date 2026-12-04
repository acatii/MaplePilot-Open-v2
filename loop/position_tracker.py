"""物理积分位置跟踪器（PositionTracker）—— 决策 1 的本土化实现。

设计来源
========
思想取自 AI3 `horizontal_motion_model.py`（197 行），**不是照搬代码**：

- AI3 用 BGR、固定 `measurement_step_px = 40.0`、`time.perf_counter`；
- 我们用 RGB、实测 `15.85`、`time.monotonic`。

**只吸收三件事**：

1. **物理积分推进**：`vx += a*dt` -> clamp -> `x += vx*dt`，每帧都推进，
   不依赖观测是否变化；
2. **稀疏量化校正**：观测只用于"偏差超过 2 个量化步长才硬拉回"，
   绝不做"每帧重锚定"（AI3 `horizontal_motion_model.py:173-177` 明确警告）；
3. **显式重锚 API**：`reanchor()` 只在换图/脱困/传送时调用。

为什么需要它
============
我们的 `VelocityEstimator` 对**量化观测做差分**。实测（`scripts/verify_quantization_noise.py`）：

    量化步长 15.85 world px，满速每帧位移仅 2.06 world px
    -> 每 7.7 帧才跨一格，87% 的帧观测不变
    -> 速度估计 stdev/真实 = 25.8%，且仅 13% 的帧有输出

预测刹车公式 `v^2/(2*drag)` 对速度是平方敏感，25.8% 的噪声会被放大。

同一组数据下，物理积分法的位置误差只有 **0.29 小地图像素**，且每帧连续输出。

与旧实现的关系（增量式改造纪律）
================================
- `VelocityEstimator` **原样保留**，作为对照实验组，一行不改；
- 本类通过 `MotionController(use_physical_model=True)` 旁路注入；
- 两者接口兼容（`observe`/`predicted_stop`/`brake_seconds`/`reset`/`velocity`），
  上层 `_drive_until_brake` 无需感知差异。

循环依赖怎么解
==============
物理积分需要知道"这一帧按了什么方向键"，但方向键是 `MotionController.decide()`
根据速度算出来的 —— 存在循环。

AI3 的解法（本类沿用）：**用上一帧的 direction 推进这一帧的物理状态**。

    第 N 帧：advance() 用第 N-1 帧的 direction 积分
             -> decide() 算出第 N 帧应该按什么键
             -> set_direction() 记录，供第 N+1 帧使用

这在物理上是正确的：按键作用到角色有延迟，第 N-1 帧的按键本来就还在生效。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: 我们实测的量化步长（world px per minimap px），来自 `MEASURED_CROWN_SCALE`。
DEFAULT_MEASUREMENT_STEP_PX: float = 15.85

#: 稀疏校正阈值：偏差超过 `step * 该倍数` 才硬拉回观测。
#:
#: AI3 用 `max(1.0, step * 2.0)`。取 2 而不是 1 的理由：
#: 正常行走时物理模型的累计误差远小于 1 个量化步长，
#: 一旦偏差达到 2 步，必然是切图/传送/被击退等真实跳变。
DEFAULT_REANCHOR_STEPS: float = 2.0

#: 单帧 dt 上限（秒）。防止卡顿后 dt 过大把速度积分带飞（AI3 同款 0.25）。
DEFAULT_MAX_DT_SECONDS: float = 0.25

#: 静止判定：松开方向键且观测持续不变超过该秒数 -> 速度清零。
DEFAULT_STILL_SECONDS: float = 0.15


@dataclass(frozen=True, slots=True)
class PositionTrackerConfig:
    """物理积分跟踪器的可调参数。

    全部可注入，保证单测确定性（不依赖真实时钟、不依赖随机）。
    """

    #: 推力加速度（world px/s^2）。
    push_accel: float = 1500.0
    #: 地面阻力加速度（world px/s^2）。
    drag_accel: float = 900.0
    #: 满速基准（world px/s）。
    max_speed: float = 125.0
    #: 移速百分比。默认 100 = 人工基准，与 config/default.toml 的 motion.speed_percent 对齐。
    speed_percent: float = 100.0
    #: 量化步长（world px per minimap px）。
    measurement_step_px: float = DEFAULT_MEASUREMENT_STEP_PX
    #: 稀疏校正阈值倍数。
    reanchor_steps: float = DEFAULT_REANCHOR_STEPS
    #: 单帧 dt 上限（秒）。
    max_dt_seconds: float = DEFAULT_MAX_DT_SECONDS
    #: 静止判定秒数。
    still_seconds: float = DEFAULT_STILL_SECONDS

    def __post_init__(self) -> None:
        for name in ("push_accel", "drag_accel", "max_speed", "speed_percent"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"PositionTrackerConfig.{name} 必须是有限数值")
            if float(value) <= 0.0:
                raise ValueError(f"PositionTrackerConfig.{name} 必须为正数")
        if not math.isfinite(float(self.measurement_step_px)) or self.measurement_step_px <= 0.0:
            raise ValueError("PositionTrackerConfig.measurement_step_px 必须为正数")
        if not math.isfinite(float(self.reanchor_steps)) or self.reanchor_steps <= 0.0:
            raise ValueError("PositionTrackerConfig.reanchor_steps 必须为正数")
        if not math.isfinite(float(self.max_dt_seconds)) or self.max_dt_seconds <= 0.0:
            raise ValueError("PositionTrackerConfig.max_dt_seconds 必须为正数")
        if not math.isfinite(float(self.still_seconds)) or self.still_seconds < 0.0:
            raise ValueError("PositionTrackerConfig.still_seconds 不能为负")

    @property
    def v_max(self) -> float:
        """当前移速下的速度上限（world px/s）。"""
        return float(self.max_speed) * float(self.speed_percent) / 100.0


class PositionTracker:
    """物理积分 + 稀疏量化校正的位置/速度跟踪器。

    接口与 `VelocityEstimator` 兼容，可直接替换注入 `MotionController`。
    """

    def __init__(self, config: PositionTrackerConfig | None = None) -> None:
        self._config = PositionTrackerConfig() if config is None else config
        #: 连续世界坐标（物理积分得到，可能带小数）。
        self._x: float | None = None
        #: 连续速度（world px/s，正为右）。
        self._vx: float = 0.0
        #: 当前按住的方向（-1 左 / 0 松 / +1 右）。由上层每帧回写。
        self._direction: int = 0
        #: 上次推进的时间戳。
        self._last_t: float | None = None
        #: 上次观测的原始值，用于判断"观测是否变化"。
        self._last_obs: float | None = None
        #: 观测连续不变的起始时刻。
        self._still_since: float | None = None
        #: 是否被判定为"撞墙/被阻挡"（此时不再积分加速）。
        self._blocked: bool = False

    # ---------- 只读属性 ----------

    @property
    def config(self) -> PositionTrackerConfig:
        """当前物理参数。"""
        return self._config

    @property
    def velocity(self) -> float:
        """当前估计的水平速度（world px/s，正为右）。"""
        return self._vx

    @property
    def position(self) -> float | None:
        """当前连续世界 X 坐标；尚无观测时为 None。"""
        return self._x

    @property
    def direction(self) -> int:
        """当前记录的方向键状态（-1/0/+1）。"""
        return self._direction

    @property
    def blocked(self) -> bool:
        """是否判定为被阻挡（撞墙/边界）。"""
        return self._blocked

    # ---------- 状态变更 ----------

    def reset(self) -> None:
        """清空全部历史（换地图/脱困后调用）。"""
        self._x = None
        self._vx = 0.0
        self._direction = 0
        self._last_t = None
        self._last_obs = None
        self._still_since = None
        self._blocked = False

    def set_direction(self, direction: int) -> None:
        """回写这一帧实际按住的方向键（-1 左 / 0 松 / +1 右）。

        由 `MotionController` 在 `decide()` 之后调用，供下一帧积分使用。
        """
        value = int(direction)
        self._direction = max(-1, min(1, value))
        if self._direction == 0:
            # 松开方向键后解除阻挡锁存（AI3 同款语义）。
            self._blocked = False

    def reanchor(self, measured_x: float, *, reset_velocity: bool = False) -> float:
        """显式重锚：把连续坐标硬拉回观测值。

        只在切图、传送、复活、脱困等**确定发生跳变**的场合调用。
        **绝不在普通帧循环里调用**（那等于每帧重锚定，是 AI3 明确警告的错误做法）。
        """
        value = float(measured_x)
        if not math.isfinite(value):
            return 0.0 if self._x is None else self._x
        self._x = value
        self._last_obs = value
        self._still_since = None
        if reset_velocity:
            self._vx = 0.0
            self._blocked = False
        return self._x

    # ---------- 核心：推进 + 校正 ----------

    def _advance(self, now: float) -> None:
        """按物理模型推进一帧（不依赖观测）。

        对应 AI3 `horizontal_motion_model.py:_advance`，但参数全部来自
        我们自己的 `PositionTrackerConfig`。
        """
        if self._last_t is None:
            self._last_t = now
            return
        dt = float(now) - float(self._last_t)
        self._last_t = float(now)
        if not math.isfinite(dt) or dt <= 0.0:
            return
        # 卡顿保护：dt 过大时钳到上限，避免一次积分把速度带飞。
        dt = min(float(self._config.max_dt_seconds), dt)

        v_max = self._config.v_max
        if self._direction != 0 and not self._blocked:
            # 有输入且在加速 -> 推力
            self._vx += float(self._direction) * float(self._config.push_accel) * dt
        elif self._vx > 0.0:
            # 无输入 -> 阻力减速
            self._vx = max(0.0, self._vx - float(self._config.drag_accel) * dt)
        elif self._vx < 0.0:
            self._vx = min(0.0, self._vx + float(self._config.drag_accel) * dt)

        # 速度钳制
        self._vx = max(-v_max, min(v_max, self._vx))

        # 位置积分（**关键**：每帧都推进，不看观测变没变）
        if self._x is not None:
            self._x += self._vx * dt

    def observe(self, x: float, now: float) -> float:
        """喂入一次量化观测，返回当前连续速度估计。

        参数
        ----
        x: 当前水平 world 坐标（整数，来自小地图换算，**量化值**）。
        now: 单调时钟读数（秒）。

        返回
        ----
        当前连续速度（world px/s），供 `predicted_stop` 使用。
        """
        if not math.isfinite(float(x)) or not math.isfinite(float(now)):
            return self._vx
        measured = float(x)
        stamp = float(now)

        # 1) 先按物理模型推进到当前时刻。
        self._advance(stamp)

        # 2) 首次观测 -> 直接锚定。
        if self._x is None:
            self._x = measured
            self._last_obs = measured
            self._still_since = stamp
            return self._vx

        # 3) 观测是否变化？用于静止/阻挡判定。
        obs_changed = (
            self._last_obs is None
            or abs(measured - float(self._last_obs)) >= 1e-6
        )
        if obs_changed:
            self._last_obs = measured
            self._still_since = stamp
            self._blocked = False
        elif self._still_since is None:
            self._still_since = stamp

        still_for = 0.0 if self._still_since is None else (stamp - self._still_since)

        # 4) 稀疏校正：只有偏差超过阈值才硬拉回（**不是每帧重锚定**）。
        step = float(self._config.measurement_step_px)
        limit = max(1.0, step * float(self._config.reanchor_steps))
        deviation = abs(float(self._x) - measured)
        if deviation > limit:
            # 真实跳变（切图/传送/被击退）：重锚并清速度。
            self._x = measured
            self._vx = 0.0
            self._blocked = False
            self._last_obs = measured
            self._still_since = stamp
            return self._vx

        # 5) 静止判定：松开方向键且观测长期不变 -> 速度清零。
        #    注意只清速度，**不把位置拉回观测**（避免惯性漂移被误当成真实移动）。
        if (
            self._direction == 0
            and still_for >= float(self._config.still_seconds)
            and abs(self._vx) > 0.0
        ):
            self._vx = 0.0

        # 6) 阻挡判定：持续按键但观测长期不变，且预测已越过一个量化步长
        #    -> 认为撞墙/到边界，停止积分加速并回到观测点。
        if (
            self._direction != 0
            and not self._blocked
            and still_for >= float(self._config.still_seconds) * 2.0
            and deviation >= max(1.0, float(self._config.measurement_step_px))
        ):
            self._blocked = True
            self._vx = 0.0
            self._x = measured

        return self._vx

    # ---------- 与 VelocityEstimator 兼容的预测接口 ----------

    def predicted_stop(
        self,
        x: float,
        velocity: float | None = None,
        *,
        input_delay: float = 0.025,
    ) -> float:
        """预测"现在松手，惯性滑行后会停在哪"。

        公式与 `VelocityEstimator.predicted_stop` 完全一致（保持行为可比）：

            stop = x + v*input_delay + sign(v)*v^2/(2*drag)
        """
        v = self._vx if velocity is None else float(velocity)
        drag = float(self._config.drag_accel)
        if drag <= 0.0:
            return float(x)
        sign = 1.0 if v >= 0.0 else -1.0
        return float(x) + v * float(input_delay) + sign * (v * v) / (2.0 * drag)

    def brake_seconds(
        self,
        velocity: float | None = None,
        *,
        input_delay: float = 0.025,
    ) -> float:
        """从当前速度匀减速到零所需时间（秒）。"""
        v = self._vx if velocity is None else float(velocity)
        drag = float(self._config.drag_accel)
        if drag <= 0.0:
            return 0.0
        return abs(v) / drag + float(input_delay)
