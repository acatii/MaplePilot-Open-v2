"""程序主入口（当前为桩）。

正式入口（命令行解析 + 循环启动）在后续阶段接入；当前只做目录锁定。
调用方请勿把本模块当作可用的机器人入口。

目录锁定规则
============
整个项目只允许在这里执行一次 ``os.chdir``，而且必须是 ``main()`` 的第一条语句。
写在模块顶层（import 期）会导致「测试导入模块就把当前目录改掉」，属于严重副作用：
pytest 收集阶段一旦触发，后续所有相对路径都会错位。

``tests/test_entrypoint_contract.py`` 会用 AST 强制检查这一点。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def main(
    argv: list[str] | None = None,
    *,
    project_root: str | Path | None = None,
) -> int:
    """锁定工作目录并启动。命令行解析在后续阶段接入。"""
    os.chdir(
        Path(project_root).resolve()
        if project_root is not None
        else Path(os.environ.get("MAPLEPILOT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    LOGGER.info("工作目录已锁定：%s（参数：%s）", Path.cwd(), argv or [])
    return 0
