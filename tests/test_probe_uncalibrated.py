"""探针的"未标定"降级逻辑测试（老板在非王冠之地地图上遇到）。

背景
====

老板反馈：不在王冠之地地图，且遇到"未标定"报错，无法测试防打转。

根因：探针未标定时直接拒绝执行。但**验证防打转其实不需要世界坐标**——
只需要一个能比较远近的坐标系。小地图像素完全够用。

修复：新增 --allow-uncalibrated，用小地图像素当坐标（scale=1, origin=0）。
本文件用 AST + 源码检查锁住这个降级路径。
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts" / "run_closed_loop_probe.py"


def _source() -> str:
    return PROBE.read_text(encoding="utf-8")


def test_probe_has_allow_uncalibrated_flag() -> None:
    """必须有 --allow-uncalibrated 参数。"""
    assert '"--allow-uncalibrated"' in _source(), (
        "探针缺少 --allow-uncalibrated，老板在未标定地图上无法测试"
    )


def test_uncalibrated_mode_uses_pixel_scale() -> None:
    """未标定模式必须用 scale=1 的像素坐标系。"""
    source = _source()
    assert "scale_x=1.0" in source and "scale_y=1.0" in source, (
        "未标定模式应把像素直接当坐标（scale=1）"
    )


def test_uncalibrated_warns_about_units() -> None:
    """必须明确告知坐标单位是像素，不是世界坐标（不能误导）。"""
    source = _source()
    assert "像素坐标模式" in source, "未标定模式应明确提示已切换到像素坐标"
    assert "不是游戏世界坐标" in source, "必须说明单位差异，避免误读日志"


def test_refusal_message_lists_all_three_options() -> None:
    """拒绝执行时要给出全部三条出路，而不是只说"去标定"。"""
    source = _source()
    assert "--allow-uncalibrated" in source
    assert "--estimate" in source
    assert "calibrate_minimap.py" in source


def test_direct_mode_does_not_require_route_file() -> None:
    """**核心**：无 --route 时也必须构造锁存器（直线测试模式）。

    这是老板明确要求的：验证防打转不该依赖特定地图路线文件。
    """
    source = _source()
    # path_latch 必须无条件构造，而不是只在 args.route 分支里。
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if getattr(target, "id", None) == "path_latch":
                # 初始赋值必须是 PathLatch()，不受 if 保护。
                value = node.value
                assert isinstance(value, ast.Call), (
                    "path_latch 应无条件初始化为 PathLatch()"
                )
                assert getattr(value.func, "id", None) == "PathLatch", (
                    "path_latch 应初始化为 PathLatch()"
                )
                return
    raise AssertionError("没有找到 path_latch 的初始化")


def test_direct_mode_message_mentions_no_route() -> None:
    """启动时必须明确告知当前是哪种模式，方便老板判断。"""
    source = _source()
    assert "直线测试" in source, "无 --route 时应提示进入直线测试模式"
    assert "A* 多路点" in source or "A\u002a 多路点" in source, (
        "有 --route 时应提示进入多路点模式"
    )
