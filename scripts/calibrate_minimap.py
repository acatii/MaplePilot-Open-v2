"""小地图 -> 世界坐标 的标定工具（离线计算，不碰游戏）。

用法
----
    # 1) 只用地图 JSON 的 bounds 做数学估算（默认假设 200px 小地图、拉伸填满）
    .venv/Scripts/python.exe scripts/calibrate_minimap.py

    # 2) 指定地图 / 小地图边长 / 适配方式
    .venv/Scripts/python.exe scripts/calibrate_minimap.py \
        --map "data/legacy/神秘岛 - 王冠之地.json" --side 200 --fit stretch

    # 3) 用实测参考点反解（唯一严谨的方式）
    #    格式：px,py,world_x,world_y  —— 小地图上点到的像素 + 它对应的世界坐标
    .venv/Scripts/python.exe scripts/calibrate_minimap.py \
        --point 0,0,-940,240 --point 200,200,940,-866

输出：一份可直接粘进代码的 MinimapCalibration，以及每个角点/中心点的换算校验。

这个脚本只做数学，不截图、不按键、不连游戏。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial.minimap_map import (  # noqa: E402  (先补齐 sys.path 再导入)
    DEFAULT_MINIMAP_SIDE_PX,
    KNOWN_MAP_BOUNDS,
    MINIMAP_FIT_CONTAIN,
    MINIMAP_FIT_STRETCH,
    AffineMinimapMapper,
    MapBounds,
    MinimapCalibration,
    MinimapMapError,
    estimate_calibration,
    solve_calibration,
)

DEFAULT_MAP: Final[str] = "data/legacy/神秘岛 - 王冠之地.json"


def read_map_bounds(map_path: Path) -> MapBounds:
    """从解包的地图 JSON 直接算出世界坐标包围盒（含所有 path_type）。"""
    raw = map_path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    while isinstance(data, list) and len(data) == 1 and isinstance(data[0], list):
        data = data[0]
    if not isinstance(data, list):
        raise SystemExit(f"地图结构无法识别（顶层不是 list）：{map_path}")
    xs: list[int] = []
    ys: list[int] = []
    for path in data:
        if not isinstance(path, dict):
            continue
        for point in path.get("points", []):
            if not isinstance(point, dict):
                continue
            pos = point.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                xs.append(int(pos[0]))
                ys.append(int(pos[1]))
    if not xs or not ys:
        raise SystemExit(f"地图里没有任何点：{map_path}")
    return MapBounds(min(xs), min(ys), max(xs), max(ys))


def _parse_point(text: str) -> tuple[float, float, float, float]:
    """解析 --point px,py,world_x,world_y。"""
    parts = text.replace("，", ",").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"参考点必须是 px,py,world_x,world_y 四个数，实际：{text!r}"
        )
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"参考点含非数字：{text!r}") from exc
    return (values[0], values[1], values[2], values[3])  # type: ignore[return-value]


def format_calibration(calibration: MinimapCalibration) -> str:
    """生成可直接粘进代码的构造片段。"""
    return (
        "MinimapCalibration(\n"
        f"    origin_x={calibration.origin_x!r},\n"
        f"    origin_y={calibration.origin_y!r},\n"
        f"    scale_x={calibration.scale_x!r},\n"
        f"    scale_y={calibration.scale_y!r},\n"
        f"    flip_y={calibration.flip_y!r},\n"
        ")"
    )


def report(calibration: MinimapCalibration, side: float) -> None:
    """打印标定参数与关键点的换算校验。"""
    mapper = AffineMinimapMapper(calibration)
    print("=" * 68)
    print("标定参数")
    print("=" * 68)
    print(format_calibration(calibration))
    print()
    print(f"一句话：1 个小地图像素 = {calibration.scale_x:.4f} world 单位 (x), "
          f"{calibration.scale_y:.4f} (y)")
    print(f"小地图 (0,0) 对应 world ({calibration.origin_x:.2f}, {calibration.origin_y:.2f})")
    print()
    print("=" * 68)
    print(f"换算校验（小地图 {side:g}px）")
    print("=" * 68)
    corners = [
        (0.0, 0.0, "左上"),
        (side, 0.0, "右上"),
        (0.0, side, "左下"),
        (side, side, "右下"),
        (side / 2.0, side / 2.0, "中心"),
    ]
    for px, py, label in corners:
        world = mapper.to_world(px, py)
        print(f"  像素({px:6.1f}, {py:6.1f}) {label}  ->  world {world}")


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="小地图 -> 世界坐标 标定工具")
    parser.add_argument("--map", default=DEFAULT_MAP, help="地图 JSON 路径")
    parser.add_argument(
        "--side", type=float, default=DEFAULT_MINIMAP_SIDE_PX,
        help="小地图物理边长（像素），默认 200",
    )
    parser.add_argument(
        "--fit", choices=(MINIMAP_FIT_STRETCH, MINIMAP_FIT_CONTAIN), default=MINIMAP_FIT_STRETCH,
        help="适配方式：stretch=拉伸填满（默认），contain=等比留黑边",
    )
    parser.add_argument("--inset", type=float, default=0.0, help="小地图四周内边距（像素）")
    parser.add_argument("--offset-x", type=float, default=0.0, help="world x 平移微调")
    parser.add_argument("--offset-y", type=float, default=0.0, help="world y 平移微调")
    parser.add_argument(
        "--point", type=_parse_point, action="append", default=None,
        help="实测参考点 px,py,world_x,world_y（可多次给；给了就反解，忽略 --fit）",
    )
    args = parser.parse_args(argv)

    try:
        if args.point:
            print(f"用 {len(args.point)} 个实测参考点反解标定 ...")
            for point in args.point:
                print(f"  像素({point[0]:g}, {point[1]:g}) -> world({point[2]:g}, {point[3]:g})")
            print()
            calibration, residual = solve_calibration(list(args.point))
            print(f"最大残差：{residual:.4f} world 单位")
            if residual > 1.0:
                print("⚠️  残差 > 1：参考点可能标错，或小地图不是纯仿射（有畸变）。")
            print()
        else:
            map_path = Path(args.map)
            if not map_path.is_file():
                print(f"地图文件不存在：{map_path}", file=sys.stderr)
                return 2
            bounds = read_map_bounds(map_path)
            print(f"地图：{map_path}")
            print(f"范围：{bounds}  宽高比 {bounds.aspect:.3f}")
            known = KNOWN_MAP_BOUNDS.get(map_path.stem)
            actual = (bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y)
            if known is not None and known != actual:
                print(f"⚠️  与 KNOWN_MAP_BOUNDS 记录不一致：{known}")
            print()
            calibration = estimate_calibration(
                bounds,
                args.side,
                fit=args.fit,
                inset_px=args.inset,
                offset_x=args.offset_x,
                offset_y=args.offset_y,
            )
    except MinimapMapError as exc:
        print(f"标定失败：{exc}", file=sys.stderr)
        return 1

    report(calibration, args.side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())