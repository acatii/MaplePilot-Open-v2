"""scripts/run_closed_loop_probe.py 的表路径离线测试（绝不打开窗口、绝不按键）。

覆盖：
- --use-calibration-table 构造的 mapper 与命令行显式参数逐位一致；
- 读不到记录（map_id/content_size 不匹配）必须抛 NotCalibratedError，不允许静默回退；
- --content-size 解析合法/非法。
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

from spatial.minimap_map import NotCalibratedError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_closed_loop_probe.py"

EXPLICIT = dict(
    origin_x=-969.7609864748747,
    origin_y=-971.5505758540166,
    scale_x=15.848176752230273,
    scale_y=15.882510983576006,
)


def _load_probe():
    """按文件路径加载探针脚本模块（scripts/ 不是包，无法常规 import）。"""
    assert SCRIPT.is_file(), f"探针脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("run_closed_loop_probe", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return _load_probe()


def _args(probe, **overrides):
    base = dict(
        use_calibration_table=True,
        map_id="神秘岛 - 王冠之地",
        content_size=(124, 85),
        estimate=False,
        origin_x=None,
        origin_y=None,
        scale_x=None,
        scale_y=None,
        flip_y=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_table_mapper_matches_explicit_cli_params(probe) -> None:
    table_mapper, note = probe.build_mapper(_args(probe))
    explicit_mapper, _ = probe.build_mapper(
        _args(
            probe,
            use_calibration_table=False,
            origin_x=EXPLICIT["origin_x"],
            origin_y=EXPLICIT["origin_y"],
            scale_x=EXPLICIT["scale_x"],
            scale_y=EXPLICIT["scale_y"],
        )
    )

    assert "实测标定表" in note
    record = table_mapper.calibration
    assert (record.origin_x, record.origin_y) == (
        EXPLICIT["origin_x"],
        EXPLICIT["origin_y"],
    )
    assert (record.scale_x, record.scale_y) == (
        EXPLICIT["scale_x"],
        EXPLICIT["scale_y"],
    )
    for pixel in ((66.5, 28.5), (70.5, 28.5), (7.5, 59.5)):
        assert table_mapper.to_world(*pixel) == explicit_mapper.to_world(*pixel)


def test_table_mapper_missing_map_raises_not_calibrated(probe) -> None:
    with pytest.raises(NotCalibratedError):
        probe.build_mapper(_args(probe, map_id="不存在的地图"))


def test_table_mapper_missing_size_raises_not_calibrated(probe) -> None:
    with pytest.raises(NotCalibratedError):
        probe.build_mapper(_args(probe, content_size=(240, 164)))


def test_parse_content_size(probe) -> None:
    assert probe.parse_content_size("124x85") == (124, 85)
    assert probe.parse_content_size("240X164") == (240, 164)
    with pytest.raises(argparse.ArgumentTypeError):
        probe.parse_content_size("124*85")
    with pytest.raises(argparse.ArgumentTypeError):
        probe.parse_content_size("0x85")
