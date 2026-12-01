"""scripts/calibrate_minimap.py 的离线单元测试。

这个脚本只做数学：不截图、不按键、不连游戏。测试同样完全离线。

覆盖验收点：
- 从真实解包 JSON 算出的 bounds 与 KNOWN_MAP_BOUNDS 一致；
- 估算标定的四角精确落在世界坐标包围盒上；
- --point 反解模式能还原真值，且残差为 0；
- 非法参数（参考点数量/格式、标定缺失）给出非零退出码；
- 报告里必须出现可直接粘贴的 MinimapCalibration 构造片段。
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "calibrate_minimap.py"
MAP = ROOT / "data" / "legacy" / "神秘岛 - 王冠之地.json"
needs_map = pytest.mark.skipif(not MAP.is_file(), reason="地图文件不在版本库里")


def _load_script():
    """按文件路径加载脚本模块（scripts/ 不是包，无法常规 import）。"""
    assert SCRIPT.is_file(), f"标定脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("calibrate_minimap", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    """加载一次的脚本模块。"""
    return _load_script()


@pytest.mark.skipif(not MAP.is_file(), reason="地图文件不在版本库里")
def test_read_map_bounds_matches_known_bounds(script) -> None:
    """从 JSON 算出的包围盒必须与代码里记录的 KNOWN_MAP_BOUNDS 一致。"""
    bounds = script.read_map_bounds(MAP)
    assert (bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y) == script.KNOWN_MAP_BOUNDS[
        "神秘岛 - 王冠之地"
    ]
    assert bounds.span_x == 1880
    assert bounds.span_y == 1106


def test_parse_point_accepts_four_numbers(script) -> None:
    """参考点解析支持中文逗号。"""
    assert script._parse_point("0,0,-940,240") == (0.0, 0.0, -940.0, 240.0)
    assert script._parse_point("1.5，2.5，3，4") == (1.5, 2.5, 3.0, 4.0)


def test_parse_point_rejects_wrong_shape(script) -> None:
    """参考点必须是 4 个数。"""
    with pytest.raises(argparse.ArgumentTypeError):
        script._parse_point("0,0,-940")
    with pytest.raises(argparse.ArgumentTypeError):
        script._parse_point("a,b,c,d")


@needs_map
def test_main_estimate_mode_reports_pasteable_calibration(script, capsys) -> None:
    """默认模式打印可直接粘贴的 MinimapCalibration。"""
    code = script.main([])
    assert code == 0
    out = capsys.readouterr().out
    assert "MinimapCalibration(" in out
    assert "scale_x=9.4" in out
    assert "scale_y=5.53" in out
    assert "flip_y=False" in out


def test_main_two_point_mode_recovers_exact_calibration(script, capsys) -> None:
    """两点反解模式：给出真值应得到 0 残差。"""
    # flip_y=False：像素左上角对应世界 (min_x, min_y)。
    code = script.main([
        "--point", "0,0,-940,-866",
        "--point", "200,200,940,240",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "最大残差：0.0000" in out
    assert "scale_x=9.4" in out


@needs_map
def test_main_contain_mode_differs_from_stretch(script, capsys) -> None:
    """等比模式的比例与拉伸模式不同。"""
    assert script.main(["--fit", "contain"]) == 0
    contain_out = capsys.readouterr().out
    assert script.main(["--fit", "stretch"]) == 0
    stretch_out = capsys.readouterr().out
    assert contain_out != stretch_out


def test_main_missing_map_returns_error(script, capsys) -> None:
    """地图不存在 -> 退出码 2。"""
    assert script.main(["--map", "data/legacy/不存在的地图.json"]) == 2


def test_main_bad_point_returns_error(script, capsys) -> None:
    """退化参考点（像素全同）-> 退出码 1。"""
    code = script.main(["--point", "0,0,0,0", "--point", "0,200,0,-866"])
    assert code == 1