"""scripts/visualize_map.py 的离线单元测试。

只验证绘图数据的准备逻辑（分段、坐标提取、统计），不比较图像像素，
因为 matplotlib 的渲染结果随版本/字体变化，逐像素比对会产生假失败。

覆盖验收点：
- 顶层嵌套的解析（A 的 JSON 是 list 套 list）；
- 点坐标提取与缺字段容错；
- 分段：真实数据必须切出多段（否则会被连成贯穿全图的假尖刺）；
- 绳子本来就是单段；
- 真实地图能生成 PNG 文件且非空。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# matplotlib 是可选依赖。scripts/visualize_map.py 已改为函数内延迟导入，
# 因此即使没装 matplotlib，本模块也能正常导入、纯数据用例仍可跑；
# 只有真正画图的用例需要它（见下方 needs_matplotlib）。
try:  # pragma: no cover - 依赖存在与否由环境决定
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]

needs_matplotlib = pytest.mark.skipif(
    matplotlib is None, reason="测试依赖 matplotlib 未安装，跳过可视化测试"
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "visualize_map.py"
MAP = ROOT / "data" / "legacy" / "神秘岛 - 王冠之地.json"


def _load_script():
    """按文件路径加载脚本模块（scripts/ 不是包，无法常规 import）。"""
    assert SCRIPT.is_file(), f"可视化脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("visualize_map", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    """加载一次的脚本模块。"""
    return _load_script()


def test_split_segments_breaks_on_large_gap(script) -> None:
    """相邻点距离 > gap 处必须断开。"""
    points = [(0, 0), (1, 0), (2, 0), (500, 0), (501, 0)]
    segments = script.split_segments(points, gap=8)
    assert len(segments) == 2
    assert segments[0] == [(0, 0), (1, 0), (2, 0)]
    assert segments[1] == [(500, 0), (501, 0)]


def test_split_segments_keeps_contiguous_run(script) -> None:
    """连续点必须保留为一段。"""
    points = [(0, 0), (1, 0), (2, 0)]
    assert script.split_segments(points, gap=8) == [points]


def test_split_segments_handles_empty(script) -> None:
    """空列表返回空。"""
    assert script.split_segments([], gap=8) == []


def test_positions_extracts_pairs(script) -> None:
    """从 points 里取出 (x, y)。"""
    path = {"points": [{"position": [1, 2]}, {"position": [3, 4]}]}
    assert script._positions(path) == [(1, 2), (3, 4)]


def test_positions_skips_malformed(script) -> None:
    """缺字段 / 非对象 / 长度不足的点必须跳过，不抛异常。"""
    path = {
        "points": [
            {"position": [1, 2]},
            {"nope": 1},
            "not-a-dict",
            {"position": [9]},
            {"position": [5, 6]},
        ]
    }
    assert script._positions(path) == [(1, 2), (5, 6)]


@pytest.mark.skipif(not MAP.is_file(), reason="地图文件不在版本库里")
def test_real_map_needs_segment_splitting(script) -> None:
    """真实地图必须切出多段——否则整条 path 会被连成假尖刺。"""
    paths = script._load_paths(MAP)
    assert len(paths) == 11, "该地图有 11 条 path"
    platform_segments = 0
    rope_segments = 0
    for path in paths:
        points = script._positions(path)
        segments = script.split_segments(points)
        if path["path_type"] == "platform":
            platform_segments += len(segments)
        elif path["path_type"] == "rope":
            rope_segments += len(segments)
    assert platform_segments > 10, "平台必须被切成多段，否则说明接缝没断开"
    assert rope_segments == 4, "绳子本来就是 4 条单段竖线"


@pytest.mark.skipif(not MAP.is_file(), reason="地图文件不在版本库里")
def test_real_map_bounds(script) -> None:
    """包围盒必须覆盖全部 path_type（含 portal）。"""
    paths = script._load_paths(MAP)
    all_points = [p for path in paths for p in script._positions(path)]
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    assert (min(xs), min(ys), max(xs), max(ys)) == (-940, -866, 940, 240)


@needs_matplotlib
@pytest.mark.skipif(not MAP.is_file(), reason="地图文件不在版本库里")
def test_plot_map_writes_png(script) -> None:
    """真实地图能生成非空 PNG。"""
    # 不用 pytest 的 tmp_path：Windows 沙箱下系统临时目录可能不可写。
    output = ROOT / ".tmp" / "test_map_visualization.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    info = script.plot_map(MAP, output)
    assert output.is_file()
    assert output.stat().st_size > 10_000
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert info["path_counts"] == {"platform": 6, "rope": 4, "portal": 1}
    assert info["portal_count"] == 4
    assert info["bounds"] == (-940, -866, 940, 240)