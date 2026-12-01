"""业务层 sleep 门禁：严禁在业务代码里直接调用 ``time.sleep``。

为什么
======
``time.sleep(2.0)`` 会让 F12、低血喝药、失焦保护全部延迟 2 秒生效。
业务层所有等待必须走 ``core.timing.wait_interruptible``。

扫描范围
========
``core/ decision/ loop/ behavior/ perception/ spatial/ capture/ safety/``。
``input/`` 是底层驱动，允许使用短脉冲 sleep（由 ``InputBackend`` 内部封装）；
``core/timing.py`` 是唯一允许真正睡眠的实现。
``loop/runner.py`` / ``loop/route_runner.py`` 是待替换的旧链路，暂时豁免，
新代码不得效仿。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BUSINESS_DIRS: tuple[str, ...] = (
    "core",
    "decision",
    "loop",
    "behavior",
    "perception",
    "spatial",
    "capture",
    "safety",
)

#: 允许直接 sleep 的文件（相对仓库根，POSIX 分隔符）。
ALLOWED_FILES: frozenset[str] = frozenset(
    {
        "core/timing.py",  # 可中断等待的唯一实现
        "loop/runner.py",  # 旧链路，待整体替换
        "loop/route_runner.py",  # 旧链路，待整体替换
    }
)

SKIPPED_PARTS = {"__pycache__", ".venv", ".git"}


def _iter_source_files() -> list[Path]:
    files: list[Path] = []
    for directory in BUSINESS_DIRS:
        base = ROOT / directory
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if SKIPPED_PARTS.intersection(path.parts):
                continue
            files.append(path)
    return sorted(files)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _sleep_calls(tree: ast.AST) -> list[int]:
    """返回直接调用 sleep 的行号列表（支持 import 别名）。"""
    time_aliases: set[str] = set()
    sleep_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "time":
                    time_aliases.add(alias.asname or "time")
        elif isinstance(node, ast.ImportFrom) and node.module == "time":
            for alias in node.names:
                if alias.name == "sleep":
                    sleep_aliases.add(alias.asname or "sleep")

    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if (
                func.attr == "sleep"
                and isinstance(func.value, ast.Name)
                and func.value.id in time_aliases
            ):
                lines.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id in sleep_aliases:
            lines.append(node.lineno)
    return sorted(set(lines))


def test_business_layer_has_no_direct_sleep() -> None:
    """业务层源码里不得出现 ``time.sleep`` / ``from time import sleep``。"""
    violations: list[str] = []
    for path in _iter_source_files():
        if _relative(path) in ALLOWED_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line in _sleep_calls(tree):
            violations.append(f"{_relative(path)}:{line}")

    assert not violations, (
        "业务层禁止直接 sleep，请改用 core.timing.wait_interruptible：\n"
        + "\n".join(violations)
    )


def test_gate_detects_known_bad_snippets() -> None:
    """门禁自检：确认它能抓到直接调用和别名调用。"""
    bad_direct = ast.parse("import time\ntime.sleep(1.0)\n")
    bad_alias = ast.parse("from time import sleep as nap\nnap(2)\n")
    assert _sleep_calls(bad_direct) == [2]
    assert _sleep_calls(bad_alias) == [2]


def test_gate_ignores_unrelated_sleep() -> None:
    """门禁不应把自定义对象的 .sleep 方法误判为 time.sleep。"""
    tree = ast.parse("foo = object()\nfoo.sleep(1)\n")
    assert _sleep_calls(tree) == []
