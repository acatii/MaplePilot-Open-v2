"""《边玩边录地图生成器》：归一化、半空轨迹过滤与输出路径安全（V4 门禁 3）。

加载方式与 tests/test_beidou_extract.py 一致：按文件路径 importlib 加载，
避免把 tools/ 脚本目录当成第三方依赖触发架构检查。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "map_recorder.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("map_recorder_for_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recorder_module = _load_module()
MapRecorder = recorder_module.MapRecorder
MapRecorderError = recorder_module.MapRecorderError
REPO_ROOT = recorder_module.ROOT


def test_exported_coordinates_stay_in_unit_interval(tmp_path: Path, monkeypatch) -> None:
    """门禁 3：导出的平台/绳索/轨迹坐标必须全部落在 [0.0, 1.0]。"""
    monkeypatch.setenv("MAPLEPILOT_HOME", str(tmp_path))
    recorder = MapRecorder()  # 不填 output_dir，验证默认走 MAPLEPILOT_HOME
    recorder.toggle()  # F9 开始
    for point in [(100, 200), (110, 200), (120, 201), (130, 200), (140, 220)]:
        recorder.record(*point)
    recorder.mark_rope(100, 200)
    recorder.toggle()  # F9 结束

    json_path, png_path = recorder.save()
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert json_path.parent == tmp_path / "maps"
    assert png_path.is_file() and png_path.stat().st_size > 0

    values: list[float] = []
    for platform in data["platforms"]:
        values.extend(platform[key] for key in ("x1", "y1", "x2", "y2"))
    for group in ("ropes", "trajectory"):
        for item in data[group]:
            values.extend((item["x"], item["y"]))
    assert values, "导出结果里必须真的有坐标"
    assert all(0.0 <= value <= 1.0 for value in values), f"坐标越界：{values}"
    assert data["platforms"], "水平跑动片段应当聚成平台"


def test_normalization_happens_once_at_finish(tmp_path: Path) -> None:
    """必须用全程边界归一化：早期点不能按当时的窄边界换算。"""
    recorder = MapRecorder(output_dir=tmp_path)
    recorder.toggle()
    for point in [(0, 0), (10, 0), (20, 0), (30, 0), (400, 0)]:
        recorder.record(*point)

    data = recorder.finish()
    xs = [point["x"] for point in data["trajectory"]]

    assert xs[0] == 0.0
    assert xs[-1] == 1.0
    assert xs[1] == pytest.approx(10 / 400)


def test_jump_trajectory_never_becomes_platform(tmp_path: Path) -> None:
    """纵轴波动 > 2px 的跳跃轨迹不得聚成"空中平台"。"""
    recorder = MapRecorder(output_dir=tmp_path)
    recorder.toggle()
    for point in [(0, 0), (10, 30), (20, 60), (30, 90)]:
        recorder.record(*point)

    data = recorder.finish()
    assert data["platforms"] == []


def test_output_dir_must_be_outside_repo(tmp_path: Path) -> None:
    """严禁把产物写进被 Git 追踪的仓库目录。"""
    with pytest.raises(MapRecorderError):
        MapRecorder(output_dir=REPO_ROOT / "tools" / "recorded")
    assert recorder_module.ensure_external(tmp_path) == tmp_path.resolve()


def test_missing_maplepilot_home_is_rejected(monkeypatch) -> None:
    """没有 MAPLEPILOT_HOME 时宁可报错，也不能默认写仓库。"""
    monkeypatch.delenv("MAPLEPILOT_HOME", raising=False)
    with pytest.raises(MapRecorderError):
        recorder_module.default_output_dir()


def test_empty_recording_cannot_export(tmp_path: Path) -> None:
    recorder = MapRecorder(output_dir=tmp_path)
    recorder.toggle()
    recorder.toggle()
    with pytest.raises(MapRecorderError):
        recorder.finish()
