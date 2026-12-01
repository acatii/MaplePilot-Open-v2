r"""小地图框选工具：截一张图，让用户点两个角，算出 x,y,w,h。

为什么需要它
============

2026-11-28 真机：自动白框检测在老板的画面上完全失效
（MinimapFrameNotFound: 第一层未能锁定小地图白色 UI 边框）。

继续调自动检测的阈值是在猜。更可靠的办法是**让用户框一次**，
然后把坐标写进命令行，彻底绕开自动检测。

这也是 AI3 参考实现的做法：MinimapTracker.set_manual_inner_box
（tracker.py:226）——「手动框由用户负责确认，不参与自动可信度淘汰」。

用法
----

    .venv\Scripts\python.exe scripts\minimap_box.py

流程：

1. 脚本截一张图，弹出窗口显示；
2. 用鼠标**点小地图左上角**，再**点右下角**；
3. 脚本打印 x,y,w,h，把它粘到闭环探针的 --minimap-box 参数里。

如果弹窗打不开（无 GUI 环境），用 --no-gui 模式：
脚本会把图存下来，你看着图告诉我坐标，我帮你填。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

import numpy as np

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture.windows import WindowsCaptureProvider  # noqa: E402
from input.foreground import abort_message, prepare_capture  # noqa: E402
from perception.frame_io import as_array, save_frame  # noqa: E402

DEFAULT_OUT: Final[str] = ".tmp/diag/minimap_pick.png"


def grab_screen(
    title: str | None, *, no_wait: bool = False
) -> np.ndarray | None:
    """截一张图，失败返回 None。

    截图前**必须**确认游戏在前台——截图截的是前台窗口，
    游戏在后台时截到的是别的窗口。
    """
    try:
        capture = (
            WindowsCaptureProvider(title=title)
            if title
            else WindowsCaptureProvider()
        )
    except Exception as exc:  # noqa: BLE001
        print(f"无法初始化截图器：{exc}", file=sys.stderr)
        return None
    window = capture.window_info()
    ok, fg_detail = prepare_capture(
        window.hwnd, title or "", seconds=5, skip=no_wait
    )
    if not ok:
        print(abort_message(fg_detail), file=sys.stderr)
        capture.close()
        return None
    try:
        frame = capture.grab()
    except Exception as exc:  # noqa: BLE001
        print(f"截图失败：{exc}", file=sys.stderr)
        return None
    finally:
        try:
            capture.close()
        except Exception:  # noqa: BLE001, S110
            pass
    return as_array(frame)


def pick_with_gui(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """用 OpenCV 窗口让用户点两个角。返回 (x, y, w, h)；ESC 取消返回 None。"""
    import cv2

    clicks: list[tuple[int, int]] = []
    window = "click TOP-LEFT then BOTTOM-RIGHT (ESC=cancel)"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        clicks.append((x, y))
        print(f"  第 {len(clicks)} 次点击：({x}, {y})")

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    cv2.imshow(window, bgr)
    print()
    print("请在弹出窗口里操作：")
    print("  1. 先点小地图【左上角】")
    print("  2. 再点小地图【右下角】")
    print("  3. 按 ESC 取消")
    print()

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC
            cv2.destroyAllWindows()
            return None
        if len(clicks) >= 2:
            cv2.destroyAllWindows()
            break

    (x1, y1), (x2, y2) = clicks[0], clicks[1]
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    width = right - left
    height = bottom - top
    if width < 20 or height < 20:
        print(f"框太小了（{width}x{height}），可能点错了。请重跑。", file=sys.stderr)
        return None
    return (left, top, width, height)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="小地图框选：点两个角算出 x,y,w,h")
    parser.add_argument("--title", default=None, help="目标窗口标题前缀")
    parser.add_argument(
        "--out", default=DEFAULT_OUT, help=f"截图保存路径（默认 {DEFAULT_OUT}）"
    )
    parser.add_argument(
        "--no-gui", action="store_true", help="不弹窗，只存图（无 GUI 环境用）"
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="跳过回车确认与倒计时（无人值守用；仍校验前台窗口）",
    )
    args = parser.parse_args(argv)

    print("正在截图（不按键）...")
    bgr = grab_screen(args.title, no_wait=args.no_wait)
    if bgr is None:
        print()
        print("截图失败。请确认：", file=sys.stderr)
        print("  1. 游戏在运行", file=sys.stderr)
        print("  2. 用的是【管理员 PowerShell】", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_frame(bgr, out_path):
        print(f"已保存截图：{out_path}  （{bgr.shape[1]}x{bgr.shape[0]}）")

    if args.no_gui:
        print()
        print("请打开上面这张图，用小地图左上角和右下角的坐标告诉我，")
        print("或自己按 --minimap-box x,y,w,h 的格式填。")
        return 0

    box = pick_with_gui(bgr)
    if box is None:
        print("已取消。")
        return 0

    left, top, width, height = box
    print()
    print("=" * 60)
    print("框选结果：")
    print(f"  位置：({left}, {top})")
    print(f"  尺寸：{width} x {height}")
    print()
    print("把下面这个参数加到闭环探针命令里：")
    print(f'  --minimap-box "{left},{top},{width},{height}"')
    print()
    print("完整命令示例：")
    print("  .venv/Scripts/python.exe scripts/run_closed_loop_probe.py")
    print('      --goal "72,40" --allow-uncalibrated')
    print(f'      --minimap-box "{left},{top},{width},{height}"')
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
