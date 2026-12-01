"""守卫：scripts/ 下不得再有手写输入装配（AGENTS.md 3.4）。

为什么需要这条测试
==================

`loop/wiring.py` 的 `wire_runtime()` 是"配置 -> 运行时依赖"的唯一装配点。
它保证三件事：

1. kill switch 一定绑定了后端（手写装配经常忘记 `validator.bind_backend`）；
2. `KeyStateManager` 一定存在（手写装配**完全不会**建它，于是没有轴互斥）；
3. `KeyWatchdog` 一定存在（手写装配同样不会建，于是没有卡键兜底）。

2026-11-28 之前，`scripts/` 下四个脚本各自手写装配，**全部漏掉了第 2、3 项**。
这正是 `AGENTS.md` 3.4「原型必须落地」点名的病根：逻辑写好了，但入口没接上。

这条测试的作用是把"已经改好"变成"不可能改回去"。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

#: 禁止在 scripts/ 里直接实例化的装配类。
#: 出现它们就意味着绕过了 wire_runtime()。
FORBIDDEN_CONSTRUCTORS = {
    "SoftwareInputBackend": "输入后端必须由 wire_runtime() 创建",
    "SafetyValidator": "安全校验器必须由 wire_runtime() 创建",
    "KeyStateManager": "按键状态管理器必须由 wire_runtime() 创建",
    "KeyWatchdog": "死锁看门狗必须由 wire_runtime() 创建",
}

#: 允许的例外：这些脚本本身就是**测后端/测装配**的底层探针，
#: 它们的职责就是直接驱动后端，走 wire_runtime 反而绕远了。
ALLOWED_EXCEPTIONS: dict[str, str] = {}


def _script_files() -> list[Path]:
    return sorted(p for p in SCRIPTS.glob("*.py") if p.name != "__init__.py")


def _instantiated_names(tree: ast.AST) -> set[str]:
    """收集所有 `Name(...)` 形式的实例化调用名。"""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return names


@pytest.mark.parametrize("path", _script_files(), ids=lambda p: p.name)
def test_script_does_not_hand_wire_input(path: Path) -> None:
    """scripts/ 下不得直接实例化输入装配类，必须走 wire_runtime()。"""
    if path.name in ALLOWED_EXCEPTIONS:
        pytest.skip(ALLOWED_EXCEPTIONS[path.name])
    tree = ast.parse(path.read_text(encoding="utf-8"))
    used = _instantiated_names(tree) & set(FORBIDDEN_CONSTRUCTORS)
    offenders = [f"{name}（{FORBIDDEN_CONSTRUCTORS[name]}）" for name in sorted(used)]
    assert not offenders, (
        f"{path.name} 存在手写装配：{offenders}。"
        "请改用 loop.wiring.wire_runtime()，否则会漏掉 key_state 与 watchdog。"
    )


def test_wire_runtime_is_used_by_real_scripts() -> None:
    """反向检查：真机脚本确实 import 了 wire_runtime（防止测试空转）。"""
    users = [
        path.name
        for path in _script_files()
        if "wire_runtime" in path.read_text(encoding="utf-8")
    ]
    assert users, "没有任何脚本使用 wire_runtime()，装配点形同虚设"
    for expected in ("run_closed_loop_probe.py", "random_walk_probe.py"):
        assert expected in users, f"{expected} 必须走 wire_runtime()"


def test_wire_runtime_creates_key_state_and_watchdog() -> None:
    """wire_runtime 的产物必须包含 key_state 与 watchdog（装配点存在的意义）。"""
    from core import load_config
    from loop.wiring import wire_runtime

    wiring = wire_runtime(load_config(root=ROOT, env={}, local_path=""))
    assert wiring.key_state is not None
    assert wiring.watchdog is not None
    assert wiring.watchdog.manager is wiring.key_state
