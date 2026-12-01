"""MaplePilot decision 包：策略库（吃 A 的 config）+ 失败恢复语料（吃 log.txt）。

阶段 4 第二部分实现 strategy：
- 输入当前角色位置（map 坐标）与目标（点或 PathPlan）
- 输出下一步方向键（right / left / up / down）+ 决策理由
- 只产出决策意图，**不直接调用输入后端**，由 loop 经 safety 执行

本阶段明确不含打怪逻辑（攻击、选目标、血蓝）——那属于阶段 4 后续部分。
硬约束与禁止事项见 README.md 与 项目简报.md。
"""

from .strategy import (
    DEFAULT_ARRIVAL_DEAD_ZONE,
    DIRECTION_KEYS,
    KEY_DOWN,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_UP,
    REASON_ARRIVED,
    REASON_HORIZONTAL,
    REASON_VERTICAL,
    Decision,
    RouteStrategy,
    StrategyError,
    make_strategy,
)

__all__ = [
    "DEFAULT_ARRIVAL_DEAD_ZONE",
    "DIRECTION_KEYS",
    "KEY_DOWN",
    "KEY_LEFT",
    "KEY_RIGHT",
    "KEY_UP",
    "REASON_ARRIVED",
    "REASON_HORIZONTAL",
    "REASON_VERTICAL",
    "Decision",
    "RouteStrategy",
    "StrategyError",
    "make_strategy",
]
