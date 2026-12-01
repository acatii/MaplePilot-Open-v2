"""把 A 解包出的地图 JSON 画成一张图（平台 / 绳子 / 传送门）。

用法（在项目根目录执行）：

    .venv/Scripts/python.exe scripts/visualize_map.py
    .venv/Scripts/python.exe scripts/visualize_map.py "data/legacy/神秘岛 - 王冠之地.json"

输出：项目根目录下的 map_visualization.png。

关于数据形状（实测结论，别改成简单折线）
----------------------------------------
A 的 path 不是一条连续折线，而是**若干段互不相连的采样片段拼在一个列表里**：
每个片段内部相邻点间距 ≤1 像素（连续采样），而片段与片段之间会直接跳 26~1750 单位
（例如 (540,-806) -> (590,-806)、(940,0) -> (-810,-26)）。
把整条 path 当成一条折线画，就会在这些接缝处拉出贯穿全图的假尖刺。
本脚本按「相邻点距离 > SEGMENT_GAP」切段，逐段绘制，尖刺消失。
绳子（rope）本来就是单段连续竖线，切段后仍是 1 段，不受影响。

为什么直接读原始 JSON 而不用 spatial.route.load_route：
load_route 是**跑图用**的严格解析器，只接受 platform / rope 两类 path_type，
遇到 portal 或 climb 会按设计抛 RouteError（避免把未支持的语义混进寻路）。
本脚本只做可视化，需要把地图上所有东西都画出来，故直接解析原始结构；
它不参与任何决策，也不产出坐标给闭环使用。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

# matplotlib 是**可选**依赖（pyproject 的 viz / dev 组），只在真正画图时才需要。
# 顶层 import 会让「没有安装 matplotlib」的环境在**模块导入阶段**就失败，
# 进而把 tests/test_visualize_map.py 整个文件打成 collection error（CI 就是这么红的）。
# 因此改为延迟导入：纯数据函数（_load_paths / _positions / split_segments）
# 无需 matplotlib 即可测试。
_MATPLOTLIB_HINT = (
    "缺少可选依赖 matplotlib（用于把地图画成 PNG）。\n"
    "安装方式：pip install -e \".[viz]\"  或  pip install matplotlib"
)


def _require_matplotlib() -> tuple[object, object, object, object]:
    """延迟导入 matplotlib 并设置无 GUI 后端。

    Returns:
        (matplotlib, plt, font_manager, Line2D)

    Raises:
        SystemExit: 未安装 matplotlib 时给出明确提示（脚本为 CLI，用退出码而非堆栈）。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # 无 GUI 后端：只出图片文件，不弹窗。

        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.lines import Line2D
    except ImportError as exc:  # pragma: no cover - 依赖缺失路径，CI 上可能触发
        raise SystemExit(_MATPLOTLIB_HINT) from exc
    return matplotlib, plt, font_manager, Line2D

#: 默认地图（项目根目录相对路径）。
DEFAULT_MAP: Final[str] = "data/legacy/神秘岛 - 王冠之地.json"

#: 默认输出文件（项目根目录）。
DEFAULT_OUTPUT: Final[str] = "map_visualization.png"

#: 相邻点距离超过该值即视为「两个不同采样片段」的接缝，断开绘制。
#: 实测片段内间距 ≤1、接缝 ≥26，取 8 有充分余量。
SEGMENT_GAP: Final[int] = 8

#: 各类路径的画法：颜色、线宽、图例文字。
STYLE: Final[dict[str, tuple[str, float, str]]] = {
    "platform": ("#2e7d32", 1.6, "platform (绿线)"),
    "rope": ("#8d5524", 2.4, "rope (棕线)"),
}
PORTAL_COLOR: Final[str] = "#d32f2f"

#: 优先使用的中文字体（按顺序找第一个存在的）。
CJK_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "Microsoft YaHei",
    "SimHei",
    "DengXian",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
)


def configure_cjk_font() -> str | None:
    """让 matplotlib 能显示中文；找不到可用字体时返回 None（图上改用英文）。

    签名保持零参数不变；matplotlib 在函数内延迟导入，使模块在未安装该可选依赖时仍可导入。
    """
    _matplotlib, plt, font_manager, _line2d = _require_matplotlib()
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in CJK_FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示
            return name
    return None


def _load_paths(map_path: Path) -> list[dict[str, object]]:
    """读地图 JSON，返回 path 列表（兼容 UTF-8 BOM 与 A 的顶层嵌套）。"""
    raw = map_path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    # A 的格式：顶层 list 套一层 list，内层才是 path 列表。
    while isinstance(data, list) and len(data) == 1 and isinstance(data[0], list):
        data = data[0]
    if not isinstance(data, list):
        raise SystemExit(f"地图结构无法识别（顶层不是 list）：{map_path}")
    return [item for item in data if isinstance(item, dict) and "points" in item]


def _positions(path: dict[str, object]) -> list[tuple[int, int]]:
    """取出一个 path 的全部点坐标。"""
    points = path.get("points")
    if not isinstance(points, list):
        return []
    out: list[tuple[int, int]] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        pos = point.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            out.append((int(pos[0]), int(pos[1])))
    return out


def split_segments(
    points: list[tuple[int, int]], gap: int = SEGMENT_GAP
) -> list[list[tuple[int, int]]]:
    """把点列表切成若干互不相连的连续片段（相邻点距离 > gap 处断开）。"""
    if not points:
        return []
    segments: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = [points[0]]
    for previous, point in zip(points, points[1:], strict=False):
        if max(abs(point[0] - previous[0]), abs(point[1] - previous[1])) > gap:
            segments.append(current)
            current = [point]
        else:
            current.append(point)
    segments.append(current)
    return segments


def plot_map(map_path: Path, output_path: Path) -> dict[str, object]:
    """画出地图并保存 PNG，返回统计信息。

    签名保持不变（tests/test_visualize_map.py 直接调用）；matplotlib 在函数内延迟导入，
    因此未安装该可选依赖时本模块仍可被导入，纯数据函数仍可测试。
    """
    _matplotlib, plt, _font_manager, Line2D = _require_matplotlib()
    font_name = configure_cjk_font()
    cjk = font_name is not None

    paths = _load_paths(map_path)
    fig, ax = plt.subplots(figsize=(16, 10), dpi=110)

    counts: dict[str, int] = {}
    segment_counts: dict[str, int] = {}
    all_x: list[int] = []
    all_y: list[int] = []
    portals: list[tuple[int, int]] = []

    for path in paths:
        path_type = str(path.get("path_type", "unknown"))
        points = _positions(path)
        if not points:
            continue
        counts[path_type] = counts.get(path_type, 0) + 1
        all_x.extend(p[0] for p in points)
        all_y.extend(p[1] for p in points)

        if path_type == "portal":
            portals.extend(points)
            continue

        color, width, _label = STYLE.get(path_type, ("#607d8b", 1.0, path_type))
        segments = split_segments(points)
        segment_counts[path_type] = segment_counts.get(path_type, 0) + len(segments)
        for segment in segments:
            if len(segment) == 1:
                # 孤立的单点采样：画一个小点，不要连成线。
                ax.plot(
                    [segment[0][0]], [segment[0][1]],
                    marker="o", markersize=2.0, color=color, linestyle="none", zorder=2,
                )
                continue
            ax.plot(
                [p[0] for p in segment],
                [p[1] for p in segment],
                color=color,
                linewidth=width,
                solid_capstyle="round",
                zorder=2,
            )

    if portals:
        ax.scatter(
            [p[0] for p in portals],
            [p[1] for p in portals],
            s=90,
            c=PORTAL_COLOR,
            marker="o",
            edgecolors="white",
            linewidths=1.2,
            zorder=5,
        )

    if all_x and all_y:
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        pad_x = max(40, int((max_x - min_x) * 0.05))
        pad_y = max(40, int((max_y - min_y) * 0.05))
        ax.set_xlim(min_x - pad_x, max_x + pad_x)
        # 翻转 Y 轴：地图 JSON 的 y 向上为正，屏幕坐标系向下为正。
        ax.set_ylim(max_y + pad_y, min_y - pad_y)
    else:
        min_x = min_y = max_x = max_y = 0

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#b0bec5", alpha=0.7)
    ax.axhline(0, color="#90a4ae", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#90a4ae", linewidth=0.8, zorder=1)
    if cjk:
        ax.set_xlabel("world x  (map 坐标)")
        ax.set_ylabel("world y  (map 坐标，已翻转 Y 轴)")
        ax.set_title(
            f"{map_path.stem}  |  范围 x[{min_x}, {max_x}] y[{min_y}, {max_y}]", fontsize=13
        )
    else:
        ax.set_xlabel("world x  (map coordinate)")
        ax.set_ylabel("world y  (map coordinate, Y axis flipped)")
        ax.set_title(
            f"{map_path.stem}  |  bounds x[{min_x}, {max_x}] y[{min_y}, {max_y}]", fontsize=13
        )

    handles = [
        Line2D([0], [0], color=color, linewidth=width, label=label)
        for color, width, label in STYLE.values()
    ]
    handles.append(
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=PORTAL_COLOR,
            markeredgecolor="white", markersize=10, label=f"portal (红点) ×{len(portals)}",
        )
    )
    ax.legend(handles=handles, loc="upper right", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return {
        "map": str(map_path),
        "output": str(output_path),
        "path_counts": counts,
        "segment_counts": segment_counts,
        "portal_count": len(portals),
        "font": font_name,
        "bounds": (min_x, min_y, max_x, max_y),
    }


def main(argv: list[str]) -> int:
    """命令行入口。"""
    map_path = Path(argv[1]) if len(argv) > 1 else Path(DEFAULT_MAP)
    output_path = Path(argv[2]) if len(argv) > 2 else Path(DEFAULT_OUTPUT)
    if not map_path.is_file():
        print(f"地图文件不存在：{map_path}")
        return 2
    info = plot_map(map_path, output_path)
    print(f"map file   : {info['map']}")
    print(f"output png : {info['output']}")
    print(f"paths      : {info['path_counts']}")
    print(f"segments   : {info['segment_counts']}")
    print(f"portals    : {info['portal_count']}")
    print(f"font       : {info['font']}")
    bounds = info["bounds"]
    print(f"bounds     : x[{bounds[0]}, {bounds[2]}] y[{bounds[1]}, {bounds[3]}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))