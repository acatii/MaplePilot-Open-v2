# scripts/ 独立探针脚本

本目录存放**不在包内**的独立可执行脚本：它们不参与 `pyproject.toml` 的包清单，
因此不计入「包数量 ≤ 15」的约束，也不属于任何阶段的业务实现。

## 职责

提供绕过 DSH 沙箱的「内外联动」验证工具。DSH 沙箱内 agent 被降到 Low 完整性，
无法向 High 完整性的客户端注入输入（Windows UIPI），所以真实输入链路只能由用户在
管理员 PowerShell 里手动执行脚本来验证。

## 输入

- 命令行参数（见各脚本 `--help`）。
- 运行环境：Windows + 管理员（High 完整性）PowerShell + 客户端窗口已打开。

## 输出

- 标准输出：一份 JSON 报告。
- 证据文件：`.tmp/` 下的 png / npy / jsonl（不纳入版本库）。
- 退出码：见各脚本的 docstring 与下方清单。

## 脚本清单

| 脚本 | 用途 | 退出码 |
|---|---|---|
| `standalone_input_probe.py` | 真实输入探针：按 1 次 right 键 0.45 秒，前后截图比对角色位移 | 0/2/3/4/5/9 |
| `run_route_probe.py` | 阶段 4 第二部分跑图探针（**旧开环**实现）：采集角色模板 + 真实主循环跑图 | 0/2/3/4/5 |
| `run_closed_loop_probe.py` | 阶段 4 第三部分闭环探针（**新闭环**实现）：视觉定位 + 反馈驱动执行 | 0/1/2/3/4/5 |
| `locator_debug.py` | 定位器调试图渲染（候选框着色 / PNG 编码 / 诊断报告），供 `--debug-locator` 调用 | 被 import |
| `calibrate_minimap.py` | 小地图 -> 世界坐标标定计算（纯离线，不碰游戏） | 0/1/2 |
| `visualize_map.py` | 把解包地图画成 `map_visualization.png`（纯离线） | 0/2 |
| `build_map_prototype.py` | 在线拼接建图命令行壳：抓帧 + 交互 + 落盘；**算法全部在 `spatial/map_stitch.py`** | 0/1/2/3/4 |
| `random_walk_probe.py` | 随机游走探针：分段随机目标 + 闭环走位，检验防卡死能力 | 0/2/3/4/5 |
| `down_key_probe.py` | 目标客户端 真机验证探针：四个场景（walk / down_flat / jump_down / climb），记录快照/调用/位移 | 0/2/3/4/9 |

## 装配必须走 wire_runtime()（硬规定）

本目录**所有**脚本的输入后端与安全校验器，一律由 `loop.wiring.wire_runtime()` 创建。

原因不是风格偏好，是**四个脚本曾经全部漏掉 `key_state` 与 `watchdog`**——
P0-2 造出来的轴互斥与卡键兜底，在真机入口上一个都没生效。手写装配会漏，
而漏掉的部分恰恰是安全件。

守卫测试 `tests/test_script_wiring.py` 用 AST 检查本目录下不得直接实例化
`SoftwareInputBackend` / `SafetyValidator` / `KeyStateManager` / `KeyWatchdog`。
新增脚本若需要真实窗口尺寸，用 `wire_runtime(config, bounds=...)`，
不要为了"我有真实尺寸"而保留一份手写装配。

## 离线脚本（不需要游戏、不需要管理员）

### calibrate_minimap.py —— 算标定参数

```powershell
# 用地图 bounds 做数学估算（默认 200px 小地图、拉伸填满）
.venv\Scripts\python.exe scripts\calibrate_minimap.py

# 用实测参考点反解（唯一严谨的方式）：px,py,world_x,world_y
.venv\Scripts\python.exe scripts\calibrate_minimap.py --point 0,0,-940,240 --point 200,200,940,-866
```

输出一段可直接粘进代码的 `MinimapCalibration(...)`，以及四角/中心的换算校验。

### visualize_map.py —— 画地图

```powershell
.venv\Scripts\python.exe scripts\visualize_map.py
```

生成项目根目录的 `map_visualization.png`：platform 绿线、rope 棕线、portal 红点，Y 轴已翻转。
需要 `pip install -e ".[viz]"`（matplotlib 是可选的 `viz` extra，运行闭环不需要它）。

**关于数据形状（重要）**：A 的 path 不是一条连续折线，而是**若干段互不相连的采样片段
拼在一个列表里**——片段内相邻点间距 ≤1 像素，片段之间会直接跳 26~1750 单位。
把整条 path 当成折线画，会在接缝处拉出贯穿全图的假尖刺。脚本按 `SEGMENT_GAP` 切段后
王冠之地实测得到 68 段平台 + 4 条绳子，图形才正确。

## down_key_probe.py 用法（目标客户端 四场景真机验证）

### 目标客户端 操作机制（老板 2026-11-28 确认）

| 动作 | 按键 |
| --- | --- |
| 平地左右 | 只按 `Left` / `Right` |
| 跳跃 | `ALT` |
| **下跳** | **`Down` + `Alt` 同时按** |
| 爬绳 | 在绳子附近按 `Up` / `Down` |

**关键纠正**：`Down` 在平地上**本来就不该**让角色移动。此前把"按 Down 不动"
当 bug 排查，方向是错的。真正的下跳必须 `Down + Alt` 组合。

### 四个场景

| `--scene` | 剧本 | 前置要求 |
| --- | --- | --- |
| `walk` | 右 0.45s -> 停 0.35s -> 左 0.45s | 角色站平台中间，左右有空地 |
| `down_flat` | 按住 Down 0.45s | 角色站平台中间 |
| `jump_down` | 按住 Down，其间按/放 Alt，最后松 Down | 角色站**有下层的平台边缘**，面朝空地 |
| `climb` | 按 Up | **先手动抓住绳子** |

### 命令

```powershell
cd ${MAPLEPILOT_PROJECT_ROOT}

# 只看剧本，不按键（普通 PowerShell 即可）
.venv\Scripts\python.exe scripts\down_key_probe.py --scene walk --dry-run

# 真正按键（必须管理员 PowerShell）
.venv\Scripts\python.exe scripts\down_key_probe.py --scene walk
.venv\Scripts\python.exe scripts\down_key_probe.py --scene down_flat
.venv\Scripts\python.exe scripts\down_key_probe.py --scene jump_down
.venv\Scripts\python.exe scripts\down_key_probe.py --scene climb
```

脚本会在按键前打印**该把角色放哪**，并等你按回车确认。

### 输出字段

| 字段 | 含义 |
| --- | --- |
| `steps[].shift_px` | 该步前后画面位移（像素），相位相关测得 |
| `steps[].moved` | 是否超过阈值（2.0px） |
| `steps[].snapshot_before` | 按下前按着什么键（查键序残留） |
| `steps[].backend_calls` | 该步实际后端调用数（查是否被安全护栏吃掉） |
| `steps[].backend_trace` | 实际 press/release 序列（查复合键是否真重叠） |
| `steps[].release_after` | 该步结束是否松开（下跳需要跨步保持） |
| `verdict` | 脚本给出的**人话结论** |

证据（每步 PNG + `report.json`）默认写到 `.tmp/down_key_probe/`。

### 怎么读结论

- `walk`：两段都应有位移。只有一边动 = 反向键切换有问题。
- `down_flat`：**位移接近 0 是正确结果**。有位移才要记录。
- `jump_down`：应有明显位移。接近 0 = `Down + Alt` 没生效，**这才是真 bug**。
- `climb`：应有位移。不动 = 没真抓住绳子，或 Up 没生效。

## run_route_probe.py 用法（真实游戏里跑跑图探针）

**前置条件**：管理员 PowerShell（High 完整性）、客户端已登录进入地图、角色可见。

```powershell
cd ${MAPLEPILOT_PROJECT_ROOT}

# 第 1 步：采集角色模板（只截一帧，不按键）
.venv\Scripts\python.exe scripts\run_route_probe.py --capture-template

# 目视确认 .tmp/route_probe/character.png 里只有角色本体；
# 若裁偏了，改脚本里的 CHARACTER_REGION 比例后重新采集。

# 第 2 步：只定位与规划，不按键（先确认坐标换算是否合理）
.venv\Scripts\python.exe scripts\run_route_probe.py --dry-run

# 第 3 步：真正跑图（最多 5 次循环，每次按住 <= 0.2 秒）
.venv\Scripts\python.exe scripts\run_route_probe.py
```

默认参数：`--template .tmp/route_probe/character.png`、
`--map data/legacy/王冠之地-新.json`、`--goal 118,60`（该地图最右下平台点）。

常用可选项：

| 参数 | 说明 |
|---|---|
| `--goal x,y` | 目标地图坐标；`--dry-run` 打印的 `located_map` 可用来核对换算 |
| `--scale-x` / `--scale-y` | 1 个地图单位 = 几个视口像素（默认 1，未标定） |
| `--min-confidence` | 模板匹配置信度下限（默认 0.8，低于此值绝不按键） |
| `--max-iterations` | 循环上限，**只能调小**（默认 5） |
| `--hold-seconds` | 单次按住秒数，**只能调小**（默认 0.2） |

**⚠️ 关于角色模板**：`data/legacy/` 只有 3354 个**怪物**模板，没有任何角色模板。
所以必须先跑第 1 步采集，否则脚本会以退出码 5 明确报错（不会瞎猜模板）。

## run_closed_loop_probe.py 用法（真实游戏里跑闭环）

**前置条件**：管理员 PowerShell（High 完整性）、客户端已登录进入地图、小地图可见。

```powershell
cd ${MAPLEPILOT_PROJECT_ROOT}

# 第 1 步：只截图 + 定位 + 换算，绝不按键（强烈建议先跑）
.venv\Scripts\python.exe scripts\run_closed_loop_probe.py --goal 500,-300 --dry-run

# 感知冒烟：连续抓 10 帧（只定位、不按键；逐帧打印链路/ROI/质心/世界坐标状态）
.venv\Scripts\python.exe scripts\run_closed_loop_probe.py --goal 500,-300 --dry-run --frames 10

# 第 2 步：用实测标定真正跑闭环（最多 5 次循环，每次按住 <= 0.2 秒）
.venv\Scripts\python.exe scripts\run_closed_loop_probe.py `
    --goal 500,-300 --origin-x -940 --origin-y 240 --scale-x 9.4 --scale-y 5.53

# 没有实测标定时，可先用数学估算跑通链路（--estimate）
.venv\Scripts\python.exe scripts\run_closed_loop_probe.py --goal 500,-300 --estimate
```

与 `run_route_probe.py` 的本质区别：旧脚本是**开环查表**（按路线表走、走完一段就假设
到了）；新脚本是**闭环**（每轮重新截图定位、按键后验证到底动没动、卡住自动小跳脱困）。

### 定位失败时怎么排查：`--debug-locator`

真实客户端上定位失败时，光看异常信息只知道"候选数 36、全被否决"，不知道死在哪一条
判据上。加上 `--debug-locator` 后，失败时会额外打印**诊断报告**并落盘三件套：

```powershell
.venv\Scripts\python.exe scripts\run_closed_loop_probe.py --goal 500,-300 --dry-run --debug-locator
```

输出到 `.tmp/locator_debug/`（已 gitignore，不会进版本库）：

| 文件 | 内容 |
| --- | --- |
| `locator_frame.png` | 失败瞬间的原始截图 |
| `locator_candidates.png` | 同一帧 + 全部候选框（按淘汰原因着色，选中框为粗黄框） |
| `locator_report.txt` | 候选明细表 + 淘汰原因直方图 |

终端同时会打印淘汰原因直方图，例如：

```text
淘汰原因统计（按数量降序）：
   25 个  第三条边能量 0.0 < 24.0（四边 0/0/0/212）
    3 个  三条最好边均匀度 0.15 < 0.44
```

这能一眼看出是"根本没有边框"（能量不足）还是"边框在但被纹理干扰"（均匀度不足）。
**只有定位失败时才会跑诊断**，成功路径不增加任何开销。

## 拼接建图脚本（build_map_prototype.py）

> **2026-11-28 重要变更**：本脚本的拼接算法已正式落地到 `spatial/map_stitch.py`
> （`AGENTS.md` 3.4 点名的「原型必须落地」病根已消除）。
> 本脚本现在**只负责抓帧、交互与命令行**，不再包含任何图像算法；
> 单元测试 `tests/test_map_stitch.py` 直接 `import spatial.map_stitch`，
> 不再用 `importlib` 动态加载脚本。
> 重构前后用同一批 14 帧离线复算，输出 PNG **逐像素完全一致**（maxdiff=0）。

**前置条件**：客户端已运行（窗口标题含 "目标客户端"）、角色可见。

```powershell
# 交互模式（推荐）：走一步、按一次回车抓一帧
.venv\Scripts\python.exe scripts\build_map_prototype.py --interactive --save-frames .tmp\stitch_frames_walk

# 自动模式：每 1.5 秒抓一帧
.venv\Scripts\python.exe scripts\build_map_prototype.py --frames 3 --interval 1.5

# 只看当前帧能锁定到什么（不拼接、不落盘）
.venv\Scripts\python.exe scripts\build_map_prototype.py --probe-only

# 离线复算：不打开窗口，直接读已保存的 frame_*.png
.venv\Scripts\python.exe scripts\build_map_prototype.py --from-frames .tmp\stitch_frames_walk
```

本脚本**只读**：只截图，绝不注入任何按键/鼠标事件。走动完全由用户手动完成。

## 禁止事项

1. 禁止在脚本里放宽安全常量（按键次数、键名、按住时长）——这些是硬编码的，
   命令行不得覆盖。
2. 禁止在脚本里直接调用 `pydirectinput`；必须经 `input/` 包的 `InputBackend`。
3. 禁止在 DSH 沙箱内（非管理员）执行 `standalone_input_probe.py`、
   `run_route_probe.py` 或 `run_closed_loop_probe.py`：前置判定会拒绝，
   但更根本的是不要在低权限下尝试注入。
4. 禁止把证据文件（`.tmp/` 下的 npy/png）提交进版本库。
5. 禁止把本目录当作包使用：不要添加 `__init__.py`。
6. 禁止在 `run_route_probe.py` / `run_closed_loop_probe.py` 里加打怪逻辑：本阶段只做跑图探针。
7. 禁止把 `--estimate` 的数学估算当成"已标定"：估算只用于跑通链路，
   真实闭环必须用 `calibrate_minimap.py --point` 的实测反解值。
8. 禁止让 `calibrate_minimap.py` / `visualize_map.py` 截图或按键：它们是纯离线数学工具。
9. **禁止在本目录重新堆积业务算法**：脚本只能是薄壳（抓帧 / 交互 / 参数解析 / 落盘）。
   任何数学或图像处理逻辑必须放进对应包（例如拼接放 `spatial/`），
   否则会再次复发「原型住在 scripts/」的病根（`AGENTS.md` 3.4，已复发两次）。
10. 禁止让 `build_map_prototype.py` 按键：它只截图，走动由用户手动完成。