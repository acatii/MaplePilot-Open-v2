"""验收脚本：把参考数据源地图骨架画成 PNG，供人工与游戏内实景比对。

用法::

    python scripts/visualize_beidou_map.py 101020000
    python scripts/visualize_beidou_map.py 120000200 --out .tmp

产物
----
``<out>/<mapId>_skeleton.png``

  左图：只画 foothold / ladderRope / portal / 刷怪点（黑底，看拓扑）
  右图：同内容叠加在官方小地图 canvas 上（看是否对齐）

为什么这样设计
--------------
老板要拿这张图和游戏里的真实平台肉眼比对，确认参考数据源数据是否 100% 通用。
所以必须**同时给出两幅**：一幅纯骨架（结构清楚），一幅叠加（对位准确）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial.beidou_map import BeidouMapLoader, load_beidou_map  # noqa: E402

#: 画布边距（像素）。
_PAD = 20

#: 骨架图上各元素颜色（BGR）。
_COLOR_FOOTHOLD = (255, 255, 255)   # 白：平台
_COLOR_LADDER = (0, 255, 0)         # 绿：绳
_COLOR_LADDER2 = (0, 200, 255)      # 黄：梯
_COLOR_PORTAL = (255, 128, 0)       # 蓝：传送门
_COLOR_SPAWN = (0, 0, 255)          # 红：刷怪点


def _world_bounds(data) -> tuple[int, int, int, int]:
    """计算地图世界坐标范围（含所有元素）。"""
    xs: list[int] = []
    ys: list[int] = []
    for fh in data.footholds:
        xs.extend((fh.x1, fh.x2))
        ys.extend((fh.y1, fh.y2))
    for lr in data.ladder_ropes:
        xs.append(lr.x)
        ys.extend((lr.y1, lr.y2))
    for pt in data.portals:
        xs.append(pt.x)
        ys.append(pt.y)
    for mob in data.mobs:
        xs.append(mob.x)
        ys.append(mob.y)
    if not xs:
        return (0, 0, 1, 1)
    return (min(xs), min(ys), max(xs), max(ys))


def _make_mapper(
    bounds: tuple[int, int, int, int], width: int, height: int
):
    """构造 world -> image 的映射函数（保持长宽比）。"""
    min_x, min_y, max_x, max_y = bounds
    span_x = max(1, max_x - min_x)
    span_y = max(1, max_y - min_y)
    scale = min((width - 2 * _PAD) / span_x, (height - 2 * _PAD) / span_y)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(_PAD + (wx - min_x) * scale)
        py = int(_PAD + (wy - min_y) * scale)
        return (px, py)

    return to_px, scale


def render_skeleton(data, width: int = 900, height: int = 700) -> np.ndarray:
    """渲染纯骨架图（黑底）。"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    bounds = _world_bounds(data)
    to_px, scale = _make_mapper(bounds, width, height)

    # 平台
    for fh in data.footholds:
        if fh.is_vertical:
            continue
        p1 = to_px(fh.x1, fh.y1)
        p2 = to_px(fh.x2, fh.y2)
        cv2.line(img, p1, p2, _COLOR_FOOTHOLD, 2, cv2.LINE_AA)

    # 绳梯
    for lr in data.ladder_ropes:
        color = _COLOR_LADDER if lr.is_ladder else _COLOR_LADDER2
        p1 = to_px(lr.x, lr.y1)
        p2 = to_px(lr.x, lr.y2)
        cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)

    # 传送门
    for pt in data.portals:
        p = to_px(pt.x, pt.y)
        cv2.circle(img, p, 4, _COLOR_PORTAL, -1, cv2.LINE_AA)

    # 刷怪点
    for mob in data.mobs:
        p = to_px(mob.x, mob.y)
        cv2.circle(img, p, 3, _COLOR_SPAWN, -1, cv2.LINE_AA)

    return img


def render_overlay(
    data, canvas_path: Path | None, width: int = 900, height: int = 700
) -> np.ndarray:
    """把骨架叠加到官方小地图 canvas 上。"""
    if canvas_path is None or not canvas_path.is_file():
        return render_skeleton(data, width, height)

    buf = np.frombuffer(canvas_path.read_bytes(), dtype=np.uint8)
    canvas = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if canvas is None:
        return render_skeleton(data, width, height)

    # 缩放到目标尺寸（保持长宽比，居中）
    ch, cw = canvas.shape[:2]
    scale = min((width - 2 * _PAD) / cw, (height - 2 * _PAD) / ch)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_NEAREST)

    img = np.zeros((height, width, 3), dtype=np.uint8)
    ox = (width - nw) // 2
    oy = (height - nh) // 2
    if resized.ndim == 3 and resized.shape[2] == 4:
        alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
        rgb = resized[:, :, :3].astype(np.float32)
        img[oy:oy + nh, ox:ox + nw] = (rgb * alpha).astype(np.uint8)
    else:
        img[oy:oy + nh, ox:ox + nw] = resized[:, :, :3]

    # 用 canvas 的映射关系画骨架
    mm = data.minimap
    if mm is None:
        return img

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        # canvas 像素坐标（flip_y=False，实测结论）
        cx = (wx + mm.center_x) * mm.canvas_width / max(1, mm.width)
        cy = (wy + mm.center_y) * mm.canvas_height / max(1, mm.height)
        return (int(ox + cx * scale), int(oy + cy * scale))

    for fh in data.footholds:
        if fh.is_vertical:
            continue
        cv2.line(img, to_px(fh.x1, fh.y1), to_px(fh.x2, fh.y2), (0, 255, 255), 1, cv2.LINE_AA)

    for lr in data.ladder_ropes:
        cv2.line(img, to_px(lr.x, lr.y1), to_px(lr.x, lr.y2), (0, 255, 0), 1, cv2.LINE_AA)

    for mob in data.mobs:
        cv2.circle(img, to_px(mob.x, mob.y), 2, (0, 0, 255), -1, cv2.LINE_AA)

    return img


def _draw_legend(img: np.ndarray, data) -> None:
    """在图左上角写统计信息。"""
    lines = [
        f"map {data.map_id}",
        f"footholds {len(data.footholds)}",
        f"ladders/ropes {len(data.ladder_ropes)}",
        f"portals {len(data.portals)}",
        f"spawns {len(data.mobs)}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            img, text, (8, 20 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把参考数据源地图骨架画成 PNG")
    parser.add_argument("map_id", type=int)
    parser.add_argument("--out", type=Path, default=Path(".tmp/map_viz"))
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=700)
    args = parser.parse_args(argv)

    loader = BeidouMapLoader()
    if not loader.exists(args.map_id):
        print(f"参考数据源数据里没有地图 {args.map_id}")
        return 1

    data = load_beidou_map(args.map_id)
    print(data.summary())

    args.out.mkdir(parents=True, exist_ok=True)

    # 按地图真实长宽比分配画布尺寸，避免竖条/横条被压扁
    bounds = _world_bounds(data)
    span_x = max(1, bounds[2] - bounds[0])
    span_y = max(1, bounds[3] - bounds[1])
    aspect = span_x / span_y

    pane_h = args.height
    pane_w = max(160, int(pane_h * aspect))
    if pane_w > args.width:
        pane_w = args.width
        pane_h = max(200, int(pane_w / aspect))

    left = render_skeleton(data, pane_w, pane_h)
    _draw_legend(left, data)

    canvas_path = loader.root / "minimap" / f"{args.map_id}.png"
    right = render_overlay(data, canvas_path, pane_w, pane_h)
    _draw_legend(right, data)

    # 两幅高度对齐
    if left.shape[0] != right.shape[0]:
        target_h = max(left.shape[0], right.shape[0])
        for arr_name in ("left", "right"):
            arr = locals()[arr_name]
            if arr.shape[0] < target_h:
                pad = target_h - arr.shape[0]
                padded = cv2.copyMakeBorder(
                    arr, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                )
                if arr_name == "left":
                    left = padded
                else:
                    right = padded

    combined = np.hstack([left, right])
    out_path = args.out / f"{args.map_id}_skeleton.png"
    ok, buf = cv2.imencode(".png", combined)
    if not ok:
        print("PNG 编码失败")
        return 1
    out_path.write_bytes(buf.tobytes())

    print(f"已保存: {out_path}  ({out_path.stat().st_size:,} bytes)")
    print("左=纯骨架  右=叠加官方小地图")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
