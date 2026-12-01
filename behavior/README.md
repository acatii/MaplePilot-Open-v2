# behavior

拟人化独立层：InputHumanizer / DecisionHumanizer / BehaviorProfile。

## 职责

- 阶段 2 实现 InputHumanizer：贝塞尔轨迹、按键时长分布、微停顿、对数正态反应时间。
- BehaviorProfile 可配置、可替换、可 A/B。
- 所有随机调用走统一 RandomSource，支持注入固定种子。

## 输入

- 输入意图与 BehaviorProfile 配置。
- 可注入的随机种子。

## 输出

- 拟人化后的输入序列与轨迹。
- 可复现的随机数流（固定种子）。

## 禁止事项

- 裸用 random 模块（硬约束 4）。
- 实现 DecisionHumanizer（MVP 明确不做）。
- 使用不可注入种子的随机源。
- 在 behavior 内直接调用键鼠库。

## 公开接口

- `RandomSource`：统一随机源，可注入 seed；`enabled=False` 时退化为确定值。
- `InputHumanizer`：`move_path` / `reaction_time` / `key_hold_duration` /
  `key_interval` / `micro_pause` / `keystroke_plan`。
- `BehaviorProfile`：轨迹点数、曲率、按键时长与间隔分布、微停顿概率等参数。
- `Keystroke` / `Point` / `plan_to_bytes`：按键计划与规范化字节序列（用于复现比对）。

## 阶段状态

阶段 2（input + behavior 输入层 + safety 骨架）：已实现 RandomSource 与 InputHumanizer。
DecisionHumanizer 按 MVP 约定不实现。
后续实现按 Agent任务指令.md 的阶段顺序推进，不得越阶段。
