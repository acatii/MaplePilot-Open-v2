# tests

单元 + 集成 + Windows 冒烟。

## 职责

- 阶段 1 提供骨架验收测试（唯一测试模块 `test_skeleton.py`）：14 包齐全、README 非空且含四章节、
  源码包只含 `__init__.py` 与 `README.md`、无第三方运行时依赖、`CURRENT_STATE.yaml` 合规。
- 后续阶段补充单元测试、集成测试与 Windows 真实截图 / DPI 冒烟。
- 阶段 4 第三部分新增 `test_self_locator.py`（小地图灰框 + HSV 黄点定位）、
  `test_minimap_map.py`（小地图→世界坐标标定）、`test_closed_loop.py`（Mock 帧闭环推演）。

## 输入

- 各包的公开接口。
- 工作区骨架文件（`pyproject.toml`、`.github/workflows/ci.yml`、`.project/CURRENT_STATE.yaml`）。

## 输出

- pytest 结果（退出码 + 报告）。
- 阶段验收门的可执行证据。

## 禁止事项

- 在测试中实现业务逻辑。
- 阶段 1 触发真实截图 / DPI / 键盘鼠标输入。
- 依赖未在 `pyproject.toml` 中声明的第三方运行时依赖。
- 测试互相依赖执行顺序，或依赖本机绝对路径。

## 阶段状态

阶段 1（项目骨架）：本包仅有 `__init__.py`、`README.md` 与骨架验收测试模块 `test_skeleton.py`。
`tests` 是 14 包中唯一按定义存放测试模块的包；其余 13 个源码包严格只有 `__init__.py` 与 `README.md`。

阶段 4 第三部分（闭环视觉定位重构）：新增 `test_self_locator.py`（小地图灰框 + HSV 黄点定位）、
`test_minimap_map.py`（小地图→世界坐标标定）、`test_closed_loop.py`（Mock 帧闭环推演）。
