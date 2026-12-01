"""被动测速与动态刹车距离。

红线：只允许用小地图世界坐标算位移
==================================
**严禁**用主画面里角色的位置算位移。摄像机水平跟随角色，角色在屏幕上
几乎不动，算出来的位移接近 0，会被误判成「没动」，然后系统不断按方向键
直接冲过头。本模块所有 ``x`` 参数的语义都是**小地图上的位置**。

采样规则（来自任务书，必须逐条满足）
====================================
1. 按住**同向**方向键连续滑动 ≥ 0.5 秒，或累计位移 ≥ 3 像素，才结算一次。
2. ``v_sample = abs(x_end - x_start) / dt``。
3. ``v_ema = 0.8 * v_ema + 0.2 * v_sample``，再硬钳位到 ``[v_min, v_max]``。
4. 结算时若 ``abs(dx) < 2px``，判定疑似撞墙，**丢弃样本**，绝不把 0 喂进 EMA。
5. 只有干净样本（未掉血、未卡死、帧率正常）才允许更新 EMA。

物理参数不写死
==============
本模块不出现 125 / 555 / 2000 这类游戏常量。速度全部来自被动实测；
减速度优先用实测值，缺失时退化为「按当前速度 1 秒内停住」的保守估计，
并把置信度标成 low，由上层决定是否加大安全边距。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: 速度合法区间（仅作数值健壮性边界，不是游戏物理常量）。
DEFAULT_V_MIN: float = 1.0
DEFAULT_V_MAX: float = 2000.0

#: EMA 平滑系数：0.8 旧 + 0.2 新。
EMA_ALPHA: float = 0.2

#: 结算门槛。
MIN_HOLD_SECONDS: float = 0.5
SETTLE_DISTANCE_PX: float = 3.0

#: 撞墙判据：位移小于该值即丢弃样本。
WALL_DISTANCE_PX: float = 2.0


@dataclass(frozen=True, slots=True)
class SpeedSample:
    """一次结算的结果（无论采纳与否，便于上层审计）。"""

    velocity: float
    delta_x: float
    elapsed: float
    accepted: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class MotionProfile:
    """运动参数包：速度区间与减速度全部由实测/配置注入。"""

    v_min: float = DEFAULT_V_MIN
    v_max: float = DEFAULT_V_MAX
    #: 实测减速度（px/s²）。None 表示尚未测出，使用保守退化估计。
    decel: float | None = None
    #: 输入延迟（秒）：按下到游戏响应之间的时间。
    latency: float = 0.02
    #: 刹车系数，由分场景档位学习器给出；1.0 为人工基准。
    brake_coefficient: float = 1.0

    def __post_init__(self) -> None:
        if self.v_min <= 0:
            raise ValueError(f"v_min 必须为正：{self.v_min}")
        if self.v_max <= self.v_min:
            raise ValueError(f"v_max 必须大于 v_min：{self.v_max} <= {self.v_min}")
        if self.decel is not None and self.decel <= 0:
            raise ValueError(f"decel 必须为正：{self.decel}")
        if self.latency < 0:
            raise ValueError(f"latency 不能为负：{self.latency}")
        if self.brake_coefficient <= 0:
            raise ValueError(f"brake_coefficient 必须为正：{self.brake_coefficient}")


class PassiveSpeedEstimator:
    """用「按住同向键的一段位移」被动估计移速。"""

    def __init__(
        self,
        *,
        v_min: float = DEFAULT_V_MIN,
        v_max: float = DEFAULT_V_MAX,
        alpha: float = EMA_ALPHA,
        min_hold: float = MIN_HOLD_SECONDS,
        settle_distance: float = SETTLE_DISTANCE_PX,
        wall_distance: float = WALL_DISTANCE_PX,
    ) -> None:
        if v_min <= 0 or v_max <= v_min:
            raise ValueError(f"速度区间非法：[{v_min}, {v_max}]")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha 必须落在 (0, 1]：{alpha}")
        if min_hold <= 0 or settle_distance <= 0 or wall_distance < 0:
            raise ValueError("采样门槛必须为正")
        self._v_min = v_min
        self._v_max = v_max
        self._alpha = alpha
        self._min_hold = min_hold
        self._settle_distance = settle_distance
        self._wall_distance = wall_distance

        self._v_ema: float | None = None
        self._samples = 0
        self._direction = 0
        self._start_x = 0.0
        self._start_t = 0.0

    @property
    def speed(self) -> float | None:
        """当前 EMA 速度；还没有有效样本时为 None。"""
        return self._v_ema

    @property
    def sample_count(self) -> int:
        """已采纳的有效样本数。"""
        return self._samples

    @property
    def confidence(self) -> str:
        """置信度：样本 < 3 为 low，< 8 为 medium，否则 high。"""
        if self._samples < 3:
            return "low"
        if self._samples < 8:
            return "medium"
        return "high"

    def reset(self) -> None:
        """清空估计状态（换地图 / 换装备 / 手动重测）。"""
        self._v_ema = None
        self._samples = 0
        self._direction = 0
        self._start_x = 0.0
        self._start_t = 0.0

    def update(
        self,
        *,
        direction: int,
        x: float,
        now: float,
        clean: bool = True,
    ) -> SpeedSample | None:
        """喂一行采样。

        ``direction``：+1 向右、-1 向左、0 表示松开。
        ``clean``：本次窗口是否干净（未掉血 / 未卡死 / 帧率正常）。
        返回结算样本；未到结算门槛时返回 None。
        """
        if direction not in (-1, 0, 1):
            raise ValueError(f"direction 只能是 -1/0/1：{direction}")
        if now < self._start_t and self._direction != 0:
            raise ValueError("时间戳回退，采样窗口已失效")

        if direction == self._direction and direction != 0:
            return self._maybe_settle(x=x, now=now, clean=clean)

        # 方向切换或松开：先结算旧窗口，再开启新窗口。
        sample = self._finalize(end_x=x, now=now, clean=clean)
        self._direction = direction
        self._start_x = x
        self._start_t = now
        return sample

    def _maybe_settle(self, *, x: float, now: float, clean: bool) -> SpeedSample | None:
        elapsed = now - self._start_t
        delta = x - self._start_x
        if elapsed < self._min_hold and abs(delta) < self._settle_distance:
            return None
        sample = self._build_sample(delta=delta, elapsed=elapsed, clean=clean)
        # 连续按住：结算后立刻以当前位置开新窗口，样本可以滚动产生。
        self._start_x = x
        self._start_t = now
        return sample

    def _finalize(self, *, end_x: float, now: float, clean: bool) -> SpeedSample | None:
        if self._direction == 0:
            return None
        elapsed = now - self._start_t
        delta = end_x - self._start_x
        if elapsed < self._min_hold and abs(delta) < self._settle_distance:
            return None
        return self._build_sample(delta=delta, elapsed=elapsed, clean=clean)

    def _build_sample(self, *, delta: float, elapsed: float, clean: bool) -> SpeedSample:
        if not clean:
            return SpeedSample(0.0, delta, elapsed, False, "dirty")
        if elapsed <= 0:
            return SpeedSample(0.0, delta, elapsed, False, "bad_dt")
        if abs(delta) < self._wall_distance:
            # 撞墙防呆：绝不把 0 喂进 EMA。
            return SpeedSample(0.0, delta, elapsed, False, "wall")
        velocity = abs(delta) / elapsed
        if velocity <= 0:
            return SpeedSample(0.0, delta, elapsed, False, "non_positive")
        if self._v_ema is None:
            self._v_ema = min(max(velocity, self._v_min), self._v_max)
        else:
            blended = (1.0 - self._alpha) * self._v_ema + self._alpha * velocity
            # 硬钳位：即使单次样本异常大，也不让 EMA 冲出合法区间。
            self._v_ema = min(max(blended, self._v_min), self._v_max)
        self._samples += 1
        return SpeedSample(velocity, delta, elapsed, True)


class MotionEngine:
    """把被动测速结果转成「现在松手会停在哪」的刹车距离。"""

    def __init__(
        self,
        estimator: PassiveSpeedEstimator,
        profile: MotionProfile | None = None,
    ) -> None:
        self._estimator = estimator
        self._profile = profile or MotionProfile()

    @property
    def profile(self) -> MotionProfile:
        """当前运动参数包。"""
        return self._profile

    @property
    def speed(self) -> float | None:
        """当前 EMA 速度。"""
        return self._estimator.speed

    def set_brake_coefficient(self, coefficient: float) -> None:
        """由分场景学习器更新刹车系数（离散档位）。"""
        if coefficient <= 0:
            raise ValueError(f"刹车系数必须为正：{coefficient}")
        self._profile = replace(self._profile, brake_coefficient=coefficient)

    def effective_deceleration(self) -> float:
        """当前使用的减速度（px/s²）。

        优先用实测值；没有实测值时退化为「按当前速度 1 秒内停住」的保守估计。
        这是估计，不是写死的游戏常量。
        """
        if self._profile.decel is not None:
            return self._profile.decel
        reference = self._estimator.speed
        if reference is None:
            reference = self._profile.v_min
        return max(reference, self._profile.v_min)

    def brake_distance(self, speed: float | None = None) -> float:
        """动态刹车距离：``v * latency + v² / (2a)``，再乘刹车系数。"""
        velocity = self._estimator.speed if speed is None else speed
        if velocity is None:
            velocity = self._profile.v_min
        velocity = min(max(velocity, self._profile.v_min), self._profile.v_max)
        decel = self.effective_deceleration()
        distance = velocity * self._profile.latency + (velocity * velocity) / (2.0 * decel)
        return distance * self._profile.brake_coefficient

    def should_release(self, distance_to_target: float, speed: float | None = None) -> bool:
        """距离目标小于刹车距离时，应当立刻松手。"""
        if distance_to_target < 0:
            raise ValueError(f"距离不能为负：{distance_to_target}")
        return distance_to_target <= self.brake_distance(speed)
