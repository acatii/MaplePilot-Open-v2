"""MaplePilot loop 包：主循环，串起 capture→perception→spatial→decision→input。

阶段 4 第三部分：``runner.py`` 是**真正闭环**的执行器——
每一步都由视觉反馈驱动，没有路径表也没有时长表：

    截图 -> 小地图灰框 + HSV 黄点定位 -> 小地图像素换算 world 坐标
    -> 与目标比较得到 dx/dy -> 误差小于到达容差即结束
    -> 方向意图 -> SafetyValidator 校验 -> 按下约 0.1 秒 -> 松开
    -> **再次截图重新定位** -> 坐标没变即判定卡住 -> 自动小跳脱困
    -> 下一轮继续修正，直到误差进入容差

``route_runner.py`` 保留旧的开环跑图器（按路径表逐点按键），
仅作历史对照与探针脚本使用，不再是主入口。

硬性安全限制：最多 5 次循环、单次按住 ≤ 0.2 秒、kill switch 必须挂载。
本阶段不含攻击 / 血蓝 / 死亡检测 / 回城（按用户指令排除）。
硬约束与禁止事项见 README.md 与 项目简报.md。
"""

from .route_runner import (
    DEFAULT_KEY_HOLD_SECONDS as ROUTE_DEFAULT_KEY_HOLD_SECONDS,
)
from .route_runner import (
    DEFAULT_LOCATE_CONFIDENCE as ROUTE_DEFAULT_LOCATE_CONFIDENCE,
)
from .route_runner import (
    STOP_PLAN_FAILED,
    CharacterLocator,
    IterationRecord,
    Located,
    LocateError,
    RouteRunner,
    RunnerError,
    RunnerLimits,
    RunResult,
)
from .runner import (
    DEFAULT_ARRIVAL_TOLERANCE,
    DEFAULT_JUMP_HOLD_SECONDS,
    DEFAULT_JUMP_KEY,
    DEFAULT_KEY_HOLD_SECONDS,
    DEFAULT_LOCATE_CONFIDENCE,
    DEFAULT_STUCK_JUMP_LIMIT,
    DEFAULT_STUCK_TOLERANCE,
    MAX_ITERATIONS,
    MAX_KEY_HOLD_SECONDS,
    STOP_ARRIVED,
    STOP_INPUT_FAILED,
    STOP_KILL_SWITCH,
    STOP_LOCATE_FAILED,
    STOP_MAX_ITERATIONS,
    STOP_NOT_CALIBRATED,
    STOP_STUCK,
    ClosedLoopResult,
    ClosedLoopRunner,
    LoopError,
    LoopLimits,
    LoopLocateError,
    LoopStep,
)
from .scroll_locator import (
    DEFAULT_LOW_SCORE,
    DEFAULT_PAUSE_AFTER_S,
    ScrollAwareLocator,
    ScrollLocateResult,
    ScrollLocatorError,
)
from .wiring import (
    DEFAULT_BOUNDS,
    RuntimeWiring,
    WiringError,
    build_backend,
    build_bounds,
    build_key_state,
    build_validator,
    build_watchdog,
    wire_runtime,
)

__all__ = [
    "DEFAULT_ARRIVAL_TOLERANCE",
    "DEFAULT_JUMP_HOLD_SECONDS",
    "DEFAULT_JUMP_KEY",
    "DEFAULT_KEY_HOLD_SECONDS",
    "DEFAULT_LOCATE_CONFIDENCE",
    "DEFAULT_STUCK_JUMP_LIMIT",
    "DEFAULT_STUCK_TOLERANCE",
    "MAX_ITERATIONS",
    "MAX_KEY_HOLD_SECONDS",
    "ROUTE_DEFAULT_KEY_HOLD_SECONDS",
    "ROUTE_DEFAULT_LOCATE_CONFIDENCE",
    "STOP_ARRIVED",
    "STOP_INPUT_FAILED",
    "STOP_KILL_SWITCH",
    "STOP_LOCATE_FAILED",
    "STOP_MAX_ITERATIONS",
    "STOP_NOT_CALIBRATED",
    "STOP_PLAN_FAILED",
    "STOP_STUCK",
    # 2A-2：滚动感知定位器
    "DEFAULT_LOW_SCORE",
    "DEFAULT_PAUSE_AFTER_S",
    "ScrollAwareLocator",
    "ScrollLocateResult",
    "ScrollLocatorError",
    "CharacterLocator",
    "ClosedLoopResult",
    "ClosedLoopRunner",
    "IterationRecord",
    "Located",
    "LocateError",
    "LoopError",
    "LoopLimits",
    "LoopLocateError",
    "LoopStep",
    "RouteRunner",
    "RunResult",
    "RunnerError",
    "RunnerLimits",
    # P0-2：配置接入
    "DEFAULT_BOUNDS",
    "RuntimeWiring",
    "WiringError",
    "build_backend",
    "build_bounds",
    "build_key_state",
    "build_validator",
    "build_watchdog",
    "wire_runtime",
]
