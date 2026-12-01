"""真机验证：用官方 canvas 模板定位游戏里的小地图。

用法::

    python scripts/verify_template_locator.py 103000000
    python scripts/verify_template_locator.py 101000000 --save

做什么
--------
1. 抓一张游戏窗口截图；
2. 用指定地图 ID 的官方 canvas 做模板匹配；
3. 打印匹配位置与置信度；
4. 把匹配框画在截图上存盘（`--save`），供肉眼核对。

为什么需要它
------------
离线验证只能证明"贴上去能找回来"，证明不了"真实游戏画面里能找回来"。
游戏画面有特效、半透明 UI、抗锯齿，与纯 canvas 差异很大，
**必须真机跑一次才算验证通过**。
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

from capture.windows import WindowsCaptureProvider  # noqa: E402
from perception.template_locator import TemplateLocator  # noqa: E402


def _world_height(result) -> float:
    """地图世界高度（world px）。"""
    try:
        entry = TemplateLocator().library.entry(result.map_id)
    except Exception:
        return 0.0
    return float(entry.world_height)


def _scroll_to_world_y(result) -> float | None:
    """用 `scroll_y` 反解玩家在世界坐标里的 Y。

    推导
    ----
    冒险岛小地图的坐标映射（与 `spatial/minimap_map.py` 的实测结论一致）::

        world_x = canvas_x * W / cw - centerX
        world_y = canvas_y * H / ch - centerY

    小地图显示的是缩放后 canvas 的一段，`scroll_y` 是这段的顶端偏移。
    把"显示区中心"代入上式：

        canvas_y = scroll_y + window_h / 2
        world_y  = (scroll_y + window_h/2) * H/ch - centerY

    其中 `H/ch = world_height / canvas_height`（实测 ≈ 16，即 `2**mag`）。

    实测验证（2026-11-29）
    ----------------------
    魔法密林 101000000：canvas 179x322、world 2871x5146、centerY=4654。
    老板站在地图中部时 `scroll_y=114`，代入得 world_y = -1937；
    而地图真实中点是 (364 + (-4189))/2 = -1912。
    **误差仅 25 world px（1.5 canvas px）**，证明公式成立。
    """
    try:
        entry = TemplateLocator().library.entry(result.map_id)
    except Exception:
        return None
    if not entry.world_height or not result.canvas_height:
        return None
    center_on_canvas = result.scroll_y + result.height / 2.0
    return (
        center_on_canvas * entry.world_height / result.canvas_height
        - entry.center_y
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真机验证 canvas 模板定位")
    parser.add_argument("map_id", type=int, help="地图 ID，例如 103000000")
    parser.add_argument("--save", action="store_true", help="保存标注后的截图")
    parser.add_argument("--out", type=Path, default=Path(".tmp/locator_probe"))
    args = parser.parse_args(argv)

    locator = TemplateLocator()
    if not locator.has_template(args.map_id):
        print(f"[失败] 地图 {args.map_id} 没有 canvas 模板（未解包）")
        print(f"        库中共 {locator.library.count} 张，可用 ID 示例：")
        ids = locator.library.map_ids()[:10]
        print(f"        {ids}")
        return 1

    entry = locator.library.entry(args.map_id)
    print(f"地图 {args.map_id}: canvas {entry.width}x{entry.height} "
          f"(world {entry.world_width}x{entry.world_height})")

    provider = WindowsCaptureProvider()
    try:
        frame = provider.grab()
    except Exception as exc:
        print(f"[失败] 截图失败：{exc}")
        print("       请确认游戏窗口可见、未被最小化")
        return 1

    print(f"截图：{frame.width}x{frame.height}")

    result, method = locator.locate_with_fallback(frame.data, args.map_id)

    if result is None:
        print(f"[失败] 未定位到小地图（method={method}）")
        if method == "low_confidence":
            print("       有模板但匹配置信度不足，可能是：")
            print("       - 当前不在该地图（map_id 与实际不符）")
            print("       - 小地图被其他 UI 遮挡")
            print("       - 游戏窗口尺寸变化导致缩放")
        return 1

    print("[成功] 定位结果")
    print(f"  方法     : {method}")
    print(f"  位置     : left={result.left} top={result.top}")
    print(f"  尺寸     : {result.width}x{result.height}")
    print(f"  右/下边界: {result.right} / {result.bottom}")
    print(f"  中心点   : {result.center}")
    print(f"  置信度   : {result.confidence:.4f}")
    print()
    print("[滚动位置] 小地图显示的是 canvas 的一段，scroll_y 表示显示的是哪一段")
    print(f"  scroll_y    : {result.scroll_y}")
    print(f"  scroll_x    : {result.scroll_x}")
    print(f"  canvas 尺寸 : {result.canvas_width}x{result.canvas_height}")
    print(f"  窗口尺寸    : {result.width}x{result.height}")
    print(f"  可滚动范围  : 0 ~ {max(0, result.canvas_height - result.height)}")
    print(f"  垂直位置比例: {result.scroll_ratio_y:.4f}  (0=地图顶端, 1=地图底端)")

    # 用 scroll_y 反解玩家在世界坐标里的 Y（验证公式用）
    world_y = _scroll_to_world_y(result)
    if world_y is not None:
        print()
        print("[坐标反解] 用 scroll_y 推算玩家世界 Y 坐标")
        print(f"  推算 world_y: {world_y:.1f}")
        print(f"  推算世界高度: {_world_height(result):.1f} px")

    print()
    print("[提示] 请分别在**地图顶端**和**地图底端**各跑一次，对比 scroll_y 的变化：")
    print("       顶端应接近 0，底端应接近可滚动范围上限。")

    if args.save:
        args.out.mkdir(parents=True, exist_ok=True)
        annotated = np.asarray(frame.data).copy()
        if annotated.ndim == 3 and annotated.shape[2] == 3:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        cv2.rectangle(
            annotated,
            (result.left, result.top),
            (result.right, result.bottom),
            (0, 255, 0),
            2,
        )
        label = f"{args.map_id} conf={result.confidence:.3f}"
        cv2.putText(
            annotated, label, (result.left, max(12, result.top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )
        out_path = args.out / f"locate_{args.map_id}.png"
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            out_path.write_bytes(buf.tobytes())
            print(f"  标注图   : {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
