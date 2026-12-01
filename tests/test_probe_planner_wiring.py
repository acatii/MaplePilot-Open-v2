"""闭环探针必须真的把 planner 传给 runner（接线可观测性守卫）。

为什么这条必须有
================

P0-3 把 PathLatch 接进了 ClosedLoopRunner，但**探针没传 planner**——
真机跑的仍是旧直线逼近，waypoint_index 永远是 0。

这类"下层接好了、上层没传参"的断链，是本项目反复出现的病根
（LayeredSelfLocator 曾因此被挡住 32 个提交）。
本文件用 AST 静态检查锁住它。
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts" / "run_closed_loop_probe.py"


def _source() -> str:
    return PROBE.read_text(encoding="utf-8")


def test_probe_passes_planner_to_runner() -> None:
    """探针必须把 planner 传给 ClosedLoopRunner。"""
    tree = ast.parse(_source())
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "ClosedLoopRunner":
            continue
        keywords = {kw.arg for kw in node.keywords}
        if "planner" in keywords:
            found = True
    assert found, (
        "探针没有把 planner 传给 ClosedLoopRunner；"
        "真机跑的会是直线逼近，路径锁存形同虚设"
    )


def test_probe_passes_path_latch_to_runner() -> None:
    """探针必须把 path_latch 传给 ClosedLoopRunner。"""
    tree = ast.parse(_source())
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "ClosedLoopRunner":
            continue
        if "path_latch" in {kw.arg for kw in node.keywords}:
            found = True
    assert found, "探针没有把 path_latch 传给 ClosedLoopRunner"


def test_probe_has_route_option() -> None:
    """探针必须有 --route 参数（否则无法启用寻路）。"""
    assert '"--route"' in _source() or "'--route'" in _source(), (
        "探针缺少 --route 参数，用户无法启用路径锁存"
    )


def test_probe_degrades_gracefully_without_route() -> None:
    """不给 --route 时进入**直线测试模式**，而不是报错退出。

    注意：旧版这里是"退化为直线逼近且不用锁存器"，
    现在改为"仍然用锁存器，只是路径只有终点一个点"——
    这样老板不依赖路线文件也能验证防打转。
    """
    source = _source()
    assert "planner = None" in source, "无 --route 时应把 planner 置空"
    assert "path_latch = PathLatch()" in source, (
        "无 --route 时仍要构造锁存器（直线测试模式）"
    )


def test_probe_reports_route_loading_failure() -> None:
    """路线文件不存在或解析失败时要给出明确错误，不能静默。"""
    source = _source()
    assert "路线文件不存在" in source
    assert "路线加载或建图失败" in source
