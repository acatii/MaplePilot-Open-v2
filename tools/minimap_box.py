"""交互式量取小地图窗口（输出 x,y,w,h 供 --minimap-box 使用）。

用途
====
自动白框检测在某些地图背景（白云/天空）下会失效
（见 `perception/self_locator.py:1548` 的已知限制）。
此时用本工具手动框一次小地图，比继续猜可靠。

用法
====
    .venv\\Scripts\\python.exe -X utf8 tools\\minimap_box.py

脚本会抓一帧、放大、存成带坐标网格的图，并给出量取指引。
**不做交互式 GUI**（避免依赖 tkinter/鼠标），只输出可复现的证据图。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from capture.windows import WindowsCaptureProvider  # noqa: E402

#: 诊断图输出目录。
OUT_DIR = ROOT / ".tmp" / "minimap_box"


def _save_png(image: np.ndarray, path: Path) -> None:
    """保存 PNG（`cv2.imwrite` 在本机 OpenCV 5.0 上不可用）。"""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path}")
    path.write_bytes(buf.tobytes())


def _draw_grid(image: np.ndarray, step: int = 20) -> np.ndarray:
    """在图上画坐标网格，便于读像素位置。"""
    out = image.copy()
    height, width = out.shape[:2]
    for x in range(0, width, step):
        color = (0, 0, 255) if x % (step * 5) == 0 else (0, 120, 255)
        cv2.line(out, (x, 0), (x, height), color, 1)
        if x % (step * 5) == 0:
            cv2.putText(out, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    for y in range(0, height, step):
        color = (0, 0, 255) if y % (step * 5) == 0 else (0, 120, 255)
        cv2.line(out, (0, y), (width, y), color, 1)
        if y % (step * 5) == 0:
            cv2.putText(out, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    provider = WindowsCaptureProvider()
    try:
        frame = provider.grab()
    except Exception as exc:  # noqa: BLE001 - 顶层诊断工具，必须给出可读信息
        print(f"抓帧失败：{exc}", file=sys.stderr)
        print("请确认游戏已启动、窗口可见。", file=sys.stderr)
        return 1

    data = frame.data
    # Frame.data 是 RGB，OpenCV 写盘要 BGR。
    bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    full = OUT_DIR / "full.png"
    _save_png(bgr, full)

    # 小地图通常在左上角，裁一块放大 4 倍并画网格。
    height, width = bgr.shape[:2]
    crop_w = min(width, int(width * 0.40))
    crop_h = min(height, int(height * 0.45))
    crop = bgr[0:crop_h, 0:crop_w]
    zoom = 4
    enlarged = cv2.resize(crop, (crop_w * zoom, crop_h * zoom), interpolation=cv2.INTER_NEAREST)
    gridded = _draw_grid(enlarged, step=20 * zoom)
    zoom_path = OUT_DIR / "minimap_zoom4x.png"
    _save_png(gridded, zoom_path)

    print("=" * 60)
    print("小地图量取工具")
    print("=" * 60)
    print(f"整帧尺寸：{width} x {height}")
    print(f"已保存整帧：{full}")
    print(f"已保存放大图（左上角 4x，带网格）：{zoom_path}")
    print()
    print("怎么读 x,y,w,h：")
    print("  1. 打开 minimap_zoom4x.png；")
    print("  2. 网格每小格 = 20 像素（图上已标数字）；")
    print("  3. 找小地图白色边框的左上角 -> 记下 (x, y)；")
    print("  4. 量出边框的宽和高 -> 记下 (w, h)；")
    print("  5. 注意：放大图是 4 倍，读到的数字要除以 4。")
    print()
    print("然后把结果这样用：")
    print("  ... --minimap-box x,y,w,h")
    print()
    print("参考：实测边框尺寸约 134x87（见 perception/self_locator.py:217）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
