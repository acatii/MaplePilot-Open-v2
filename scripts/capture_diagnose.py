r"""截图诊断：把当前游戏画面存下来，并自动分析小地图为什么找不到。

为什么需要这个脚本
==================

老板在真机上遇到 `MinimapFrameNotFound: 第一层未能锁定小地图白色 UI 边框`。
这类失败**必须看到实际画面**才能判断，靠猜是浪费时间：

- 可能小地图根本没有白色边框（私服 UI 不同）；
- 可能小地图不在左上象限；
- 可能有边框但被其他 UI 遮挡；
- 可能边框颜色不是纯白（S=0, V=255）。

本脚本做三件事：

1. 截一张全屏图存到 `.tmp\diag\`；
2. 裁出左上象限单独存一张（方便肉眼比对）；
3. 自动分析并打印诊断结论：白色像素分布、候选矩形、失败原因。

用法
----

    # 简单模式：直接截图并分析
    .venv\Scripts\python.exe scripts\capture_diagnose.py

    # 指定窗口标题
    .venv\Scripts\python.exe scripts\capture_diagnose.py --title YOUR_CLIENT_TITLE

    # 只截图不分析（画面内容很复杂时）
    .venv\Scripts\python.exe scripts\capture_diagnose.py --no-analyze

**注意：本脚本绝不按键，只截图。**
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture.windows import WindowsCaptureProvider  # noqa: E402
from input.foreground import abort_message, prepare_capture  # noqa: E402
from perception.frame_io import as_array, save_frame  # noqa: E402

DEFAULT_OUT_DIR: Final[str] = ".tmp/diag"


def analyze_white_frame(bgr: np.ndarray) -> dict[str, object]:
    """分析白色像素分布，判断白框检测为什么失败。

    不修改任何状态，只输出诊断数据。返回的字典直接打印给用户看。
    """
    import cv2

    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 我们的检测器要求：V>=white_min_value 且 S<=white_max_sat。
    white_strict = (hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 40)
    # 放宽版：只要够亮就算白（容忍偏色/偏灰的边框）。
    white_loose = hsv[:, :, 2] >= 150

    quadrant_h = max(1, height // 2)
    quadrant_w = max(1, width // 2)
    q_strict = white_strict[:quadrant_h, :quadrant_w]
    q_loose = white_loose[:quadrant_h, :quadrant_w]

    return {
        "frame_size": (width, height),
        "strict_white_total": int(white_strict.sum()),
        "strict_white_quadrant": int(q_strict.sum()),
        "loose_white_quadrant": int(q_loose.sum()),
        "strict_white_ratio_quadrant": round(
            float(q_strict.mean()) if q_strict.size else 0.0, 5
        ),
        "loose_white_ratio_quadrant": round(
            float(q_loose.mean()) if q_loose.size else 0.0, 5
        ),
        "mean_brightness": round(float(gray.mean()), 2),
        "max_brightness": int(gray.max()),
        "dark_ratio": round(float((gray <= 60).mean()), 4),
    }


def find_dark_rectangles(
    bgr: np.ndarray, *, min_side: int = 40
) -> list[tuple[int, int, int, int]]:
    """找出画面里的**深色矩形**（小地图内部通常是深色画布）。

    这是"白框检测失败"时的兜底线索：即使没有白框，
    小地图内部那块深色区域仍然存在。
    """
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 深色区域二值化 -> 形态学闭运算补齐内部纹理 -> 找轮廓。
    mask = (gray <= 60).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rects: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_side or h < min_side:
            continue
        if w > bgr.shape[1] * 0.9 or h > bgr.shape[0] * 0.9:
            continue
        # 只要"像小地图"的：不太扁、面积占比合理。
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 3.0:
            continue
        rects.append((x, y, w, h))

    # 按面积从大到小，最多给 8 个候选。
    rects.sort(key=lambda r: r[2] * r[3], reverse=True)
    return rects[:8]


def print_report(info: dict[str, object], rects: list[tuple[int, int, int, int]]) -> None:
    """打印人读的诊断结论。"""
    print("=" * 60)
    print("画面分析")
    print("=" * 60)
    width, height = info["frame_size"]
    print(f"画面尺寸：{width} x {height}")
    print(f"平均亮度：{info['mean_brightness']}   最大亮度：{info['max_brightness']}")
    print(f"深色像素占比（<=60）：{info['dark_ratio']}")
    print()
    print("白色像素分布：")
    print("  严格白（V>=200 且 S<=40）：")
    print(f"    全画面 {info['strict_white_total']} 个")
    print(f"    左上象限 {info['strict_white_quadrant']} 个"
          f"（占比 {info['strict_white_ratio_quadrant']}）")
    print("  宽松白（V>=150）：")
    print(f"    左上象限 {info['loose_white_quadrant']} 个"
          f"（占比 {info['loose_white_ratio_quadrant']}）")
    print()

    strict_ratio = float(info["strict_white_ratio_quadrant"])
    loose_ratio = float(info["loose_white_ratio_quadrant"])

    print("=" * 60)
    print("诊断结论")
    print("=" * 60)
    if strict_ratio < 0.001:
        if loose_ratio > 0.005:
            print("【推断】左上象限几乎没有【严格白】像素，但有不少【宽松白】。")
            print("  -> 边框可能不是纯白，而是偏灰/偏黄。")
            print("  -> 建议：放宽检测阈值，或用手动 ROI。")
        else:
            print("【推断】左上象限几乎没有白色像素。")
            print("  -> 可能：小地图根本没有白色边框（私服 UI 不同）。")
            print("  -> 可能：小地图不在左上角。")
            print("  -> 建议：看截图确认小地图位置，用手动 ROI。")
    else:
        print("左上象限有白色像素，但检测器仍失败。可能原因：")
        print("  -> 白线不够长（min_h_run / min_v_run 门槛太高）")
        print("  -> 框内不够暗（min_dark_fraction 门槛太高）")
        print("  -> 长宽比超出限制（max_aspect）")

    print()
    print("深色矩形候选（可能是小地图内部画布）：")
    if not rects:
        print("  未找到符合尺寸的深色矩形。")
    else:
        for index, (x, y, w, h) in enumerate(rects, start=1):
            print(f"  {index}. 位置 ({x}, {y})  尺寸 {w} x {h}")
        print()
        print("  -> 如果某个候选看起来就是小地图，记下它的坐标，")
        print("     可以用手动 ROI 直接指定，绕开自动检测。")
    print()


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="截图诊断：保存画面并分析小地图检测失败原因")
    parser.add_argument(
        "--title", default=None, help="目标窗口标题前缀（默认自动探测占位关键字）"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT_DIR, help=f"输出目录（默认 {DEFAULT_OUT_DIR}）"
    )
    parser.add_argument("--no-analyze", action="store_true", help="只截图不分析")
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="跳过回车确认与倒计时（无人值守用；仍校验前台窗口）",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("正在截图（不按键，只读取画面）...")
    try:
        capture = (
            WindowsCaptureProvider(title=args.title)
            if args.title
            else WindowsCaptureProvider()
        )
    except Exception as exc:  # noqa: BLE001 - 诊断脚本要给出明确原因
        print(f"无法初始化截图器：{exc}", file=sys.stderr)
        print()
        print("可能原因：", file=sys.stderr)
        print("  1. 游戏没运行", file=sys.stderr)
        print("  2. 没用管理员 PowerShell（UIPI 会拦截）", file=sys.stderr)
        print("  3. 窗口标题不匹配", file=sys.stderr)
        return 2

    # **截图前必须确认游戏在前台**。
    #
    # 2026-11-28 事故：本脚本第一版没有这一步，截到的是 PowerShell 黑屏，
    # 于是"白框检测失败"被误判成识别算法的问题，白查了一轮阈值。
    # 截图截的是前台窗口——游戏在后台时，截到的根本不是游戏。
    window = capture.window_info()
    ok, fg_detail = prepare_capture(
        window.hwnd, args.title or "", seconds=5, skip=args.no_wait
    )
    if not ok:
        print(abort_message(fg_detail), file=sys.stderr)
        print(file=sys.stderr)
        print("截图必须在游戏窗口处于前台时进行，否则截到的是别的窗口。", file=sys.stderr)
        capture.close()
        return 6

    try:
        frame = capture.grab()
    except Exception as exc:  # noqa: BLE001
        print(f"截图失败：{exc}", file=sys.stderr)
        return 3
    finally:
        try:
            capture.close()
        except Exception:  # noqa: BLE001, S110
            pass

    bgr = as_array(frame)
    if bgr is None:
        print("截图返回了空数据，无法分析。", file=sys.stderr)
        return 4

    # 存完整画面。
    full_path = out_dir / f"screen_{stamp}.png"
    ok = save_frame(bgr, full_path)
    if not ok:
        print(f"保存失败：{full_path}", file=sys.stderr)
        return 5
    print(f"已保存完整画面：{full_path}")
    print(f"  尺寸：{bgr.shape[1]} x {bgr.shape[0]}")

    # 存左上象限（小地图应该在这里）。
    qh = max(1, bgr.shape[0] // 2)
    qw = max(1, bgr.shape[1] // 2)
    quad_path = out_dir / f"quadrant_{stamp}.png"
    if save_frame(bgr[:qh, :qw], quad_path):
        print(f"已保存左上象限：{quad_path}")

    if args.no_analyze:
        print()
        print("已跳过分析。请把上面的 PNG 发给项目负责人。")
        return 0

    info = analyze_white_frame(bgr)
    rects = find_dark_rectangles(bgr)
    print()
    print_report(info, rects)

    print("=" * 60)
    print("请把以下文件发给项目负责人：")
    print(f"  1. {full_path}   （完整画面）")
    print(f"  2. {quad_path}   （左上象限）")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
