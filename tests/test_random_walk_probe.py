"""scripts/random_walk_probe.py 的离线测试（绝不打开窗口、绝不按键）。

覆盖：
- 目标生成：bounds 内缩 40、距传送门 >=40、距当前位置 16~64；
- 安全停止：连续卡住 / 连续 2 段失败；
- --dry-run 3 段冒烟（不按键）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from spatial.coordinate import Coordinate

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "random_walk_probe.py"


def _load_probe():
    assert SCRIPT.is_file(), f"脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("random_walk_probe", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return _load_probe()


def test_generate_target_respects_bounds_portals_distance(probe) -> None:
    rng = random.Random(20261109)
    current = Coordinate.map_point(0, 0)
    for _ in range(200):
        target = probe.generate_target(rng, current)
        assert -900 <= target.x <= 900
        assert -826 <= target.y <= 200
        distance = current.distance_to(target)
        assert 16 <= distance <= 64
        for px, py in probe.PORTALS:
            assert ((target.x - px) ** 2 + (target.y - py) ** 2) ** 0.5 >= 40
        assert target != current


def test_evaluate_segment_stuck_stops_immediately(probe) -> None:
    result = SimpleNamespace(arrived=False, stop_reason=probe.STOP_STUCK + "：示范")
    streak, reason = probe.evaluate_segment(result, 0)
    assert streak == 0
    assert reason == "连续卡住安全停止"


def test_evaluate_segment_two_consecutive_failures_stop(probe) -> None:
    failed = SimpleNamespace(arrived=False, stop_reason="已达最大循环次数")
    streak, reason = probe.evaluate_segment(failed, 0)
    assert (streak, reason) == (1, None)
    streak, reason = probe.evaluate_segment(failed, streak)
    assert streak == 2
    assert reason == "连续 2 段失败"
    arrived = SimpleNamespace(arrived=True, stop_reason="已到达目标")
    assert probe.evaluate_segment(arrived, 1) == (0, None)


def test_dry_run_generates_three_segments(probe, capsys) -> None:
    code = probe.main(["--dry-run", "--segments", "3", "--start-x", "84", "--start-y", "-11"])
    assert code == 0
    out = capsys.readouterr().out
    assert "dry-run 完成：3 段目标已生成；未打开窗口、未按键。" in out
    payload = json.loads(out[out.index("{"): out.rindex("}") + 1])
    assert len(payload["segments"]) == 3
    for segment in payload["segments"]:
        assert segment["distance"] <= 64
        assert "target" in segment and "start" in segment


def test_generate_target_requires_at_least_one_pixel_component(probe) -> None:
    """修复：max(|dx|,|dy|) 必须 >=16（1 像素），否则按键无法产生像素级移动。"""
    rng = random.Random(20261110)
    current = Coordinate.map_point(0, 0)
    for _ in range(200):
        target = probe.generate_target(rng, current)
        dx = target.x - current.x
        dy = target.y - current.y
        assert max(abs(dx), abs(dy)) >= 16
        # 原有约束不被破坏
        assert -900 <= target.x <= 900
        assert -826 <= target.y <= 200
        assert 16 <= current.distance_to(target) <= 64
        for px, py in probe.PORTALS:
            assert ((target.x - px) ** 2 + (target.y - py) ** 2) ** 0.5 >= 40




def test_resolve_segment_start_uses_final_world(probe) -> None:
    """final_world 可用时直接作为下一段起点，不再重新定位。"""
    final = Coordinate.map_point(-328, -58)
    result = SimpleNamespace(final_world=final)

    def _boom():
        raise AssertionError("final_world 可用时不应重新定位")

    coord, error = probe.resolve_segment_start(result, _boom)
    assert coord == final
    assert error is None


def test_resolve_segment_start_relocates_when_final_world_none(probe) -> None:
    """final_world=None 时必须重新定位，用实际位置作为下一段起点。"""
    actual = Coordinate.map_point(-328, -58)
    result = SimpleNamespace(final_world=None)
    coord, error = probe.resolve_segment_start(result, lambda: actual)
    assert coord == actual
    assert error is None


def test_resolve_segment_start_relocate_failure_stops_safely(probe) -> None:
    """重新定位失败时返回明确停止原因，不猜测坐标。"""
    result = SimpleNamespace(final_world=None)

    def _fail():
        raise RuntimeError("找不到黄点")

    coord, error = probe.resolve_segment_start(result, _fail)
    assert coord is None
    assert error is not None
    assert "段间重新定位失败" in error


def test_parse_content_size(probe) -> None:
    assert probe.parse_content_size("124x85") == (124, 85)
    with pytest.raises(argparse.ArgumentTypeError):
        probe.parse_content_size("bad")
