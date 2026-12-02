# MaplePilot

一个面向**目标客户端**的视觉自动化 Agent：纯视觉定位 + 模拟输入，带运行时安全护栏。

## 定位

- **大脑**：优先级状态机 + 离散档位微调（`decision/scene_tuner.py`），不引入端到端强化学习。
- **眼睛**：OpenCV 负责静态 UI（小地图黄点、血条白边、伤害数字色块）；
  动态怪物识别只保留接口（`perception/yolo.py` 空壳），MVP 不实现推理。
- **记忆**：有解包数据时走平台拓扑寻路；无数据时走 3×2 虚拟网格。

运行时安全：F12 全局急停、失焦自动松键、速率限制、低置信结果不触发输入。

## 配置（脱敏）

仓库只提供默认配置与模板，**个人配置永不入库**：

```bash
cp config/local.toml.example config/local.toml
# 按需修改 local.toml；该文件已被 .gitignore 排除
```

- 字段与 `config/default.toml` 完全对齐，删除某键即表示沿用默认值。
- 读取顺序：代码硬编码默认 < `config/default.toml` < `config/local.toml` < 环境变量 < CLI。
- 私有数据（解包地图、截图、校准结果）请放在 `MAPLEPILOT_HOME` 指定的仓库外目录。

## 运行入口

**当前没有正式入口**。`loop/entrypoint.py` 目前只做目录锁定，属于桩实现；
验证链路请使用 `scripts/` 下的探针脚本，例如：

```bash
python scripts/run_closed_loop_probe.py --help
```

《边玩边录地图生成器》位于 `tools/map_recorder.py`（F9 开始/结束，产物写入
`MAPLEPILOT_HOME/maps`，拒绝写入仓库内路径）。

## 开发与测试

```bash
python -m ruff check .
python -m pytest -q
```

要求：ruff 与 pytest 全绿；新增代码必须带测试；坐标必须携带 `map` / `viewport` 标识；
业务层等待必须使用 `core.timing.wait_interruptible`。

## 许可

MIT，见 [LICENSE](LICENSE)。
