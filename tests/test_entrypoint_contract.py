"""入口契约：``os.chdir`` 只允许出现在 ``loop/entrypoint.py`` 的 main() 开头。"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from loop.entrypoint import main

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "loop" / "entrypoint.py"
SKIPPED_PARTS = {"__pycache__", ".venv", ".git", ".tmp"}


def _is_chdir_call(node: ast.AST) -> bool:
    """结构判定：``os.chdir(...)`` 或直接 ``chdir(...)``。"""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        return (
            func.attr == "chdir"
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
        )
    return isinstance(func, ast.Name) and func.id == "chdir"


def _chdir_calls(tree: ast.AST) -> list[int]:
    """返回调用 os.chdir 的行号（兼容 from os import chdir）。"""
    os_aliases: set[str] = set()
    chdir_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_aliases.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "chdir":
                    chdir_aliases.add(alias.asname or "chdir")

    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if (
                func.attr == "chdir"
                and isinstance(func.value, ast.Name)
                and func.value.id in os_aliases
            ):
                lines.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id in chdir_aliases:
            lines.append(node.lineno)
    return sorted(set(lines))


def _source_files() -> list[Path]:
    """只扫描生产代码；测试自身需要 chdir 恢复现场，不参与门禁。"""
    files: list[Path] = []
    for path in ROOT.rglob("*.py"):
        if SKIPPED_PARTS.intersection(path.parts):
            continue
        if path.is_relative_to(ROOT / "tests"):
            continue
        files.append(path)
    return files


def test_os_chdir_only_in_entrypoint() -> None:
    """除入口文件外，任何模块都不得改写进程工作目录。"""
    violations: list[str] = []
    for path in _source_files():
        if path == ENTRYPOINT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line in _chdir_calls(tree):
            violations.append(f"{path.relative_to(ROOT).as_posix()}:{line}")
    assert not violations, "os.chdir 只允许出现在 loop/entrypoint.py：\n" + "\n".join(
        violations
    )


def test_entrypoint_chdir_is_first_statement_of_main() -> None:
    """``os.chdir`` 必须是 main() 的第一条语句，不能在模块顶层。"""
    tree = ast.parse(ENTRYPOINT.read_text(encoding="utf-8"), filename=str(ENTRYPOINT))

    module_level_calls = [
        statement
        for statement in tree.body
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and any(_is_chdir_call(node) for node in ast.walk(statement))
    ]
    assert not module_level_calls, "禁止在模块顶层执行 os.chdir"

    main_functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    assert len(main_functions) == 1, "entrypoint 必须且只能定义一个 main()"
    body = main_functions[0].body
    assert body, "main() 不能为空"
    statements = list(body)
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        statements = statements[1:]  # 跳过函数 docstring
    assert statements, "main() 除 docstring 外必须有实际语句"
    first = statements[0]
    assert isinstance(first, ast.Expr) and any(
        _is_chdir_call(node) for node in ast.walk(first)
    ), "os.chdir 必须是 main() 的第一条可执行语句"


def test_main_locks_requested_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真正调用 main() 时，工作目录应切到指定根目录。"""
    original = Path.cwd()
    try:
        assert main([], project_root=tmp_path) == 0
        assert Path.cwd() == tmp_path.resolve()
    finally:
        os.chdir(original)
