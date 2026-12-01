r"""列出所有可截图窗口：确认脚本到底会截哪个窗口。

为什么需要它
============

实测本机同时存在**两个**含 "YOUR_CLIENT_TITLE" 的窗口：

    YOUR_CLIENT_TITLE-V1.33 (1.33.27) [33ms]   客户区 1280x720  （游戏本体）
    YOUR_CLIENT_TITLE 启动器                     客户区  980x640  （启动器）

如果脚本截到了启动器，白框检测当然失败——但那不是"识别算法不行"，
而是**截错了窗口**。这个工具让你一眼看清：

- 有几个候选窗口；
- 每个窗口的标题、尺寸、位置；
- 脚本会选哪一个（按面积最大的规则）。

用法
----

    .venv\Scripts\python.exe scripts/list_windows.py

**本脚本只枚举窗口，不截图、不按键。**
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture.windows import (  # noqa: E402
    DEFAULT_WINDOW_TITLES,
    find_window_by_title,
    list_capturable_windows,
)


def main() -> int:
    """命令行入口。"""
    print("=" * 70)
    print("当前所有可截图窗口（按面积从大到小）")
    print("=" * 70)

    try:
        windows = list_capturable_windows()
    except Exception as exc:  # noqa: BLE001
        print(f"枚举窗口失败：{exc}", file=sys.stderr)
        return 2

    if not windows:
        print("没有找到任何可截图窗口。")
        print()
        print("可能原因：")
        print("  1. 游戏没运行")
        print("  2. 窗口被最小化")
        return 3

    for index, (hwnd, title) in enumerate(windows, start=1):
        marker = "  "
        for keyword in DEFAULT_WINDOW_TITLES:
            if keyword.lower() in title.lower():
                marker = "->"
                break
        print(f"{marker} {index}. hwnd={hwnd:<10} {title}")

    print("=" * 70)
    print("脚本会选哪个窗口")
    print("=" * 70)
    print()
    print("规则：标题含 YOUR_CLIENT_TITLE，且客户区面积最大（游戏本体必然比启动器大）。")
    print()

    for keyword in DEFAULT_WINDOW_TITLES:
        hwnd = find_window_by_title(keyword)
        if hwnd is None:
            print(f"关键字 {keyword!r}：❌ 没有匹配窗口")
        else:
            matched_title = next(
                (t for h, t in windows if h == hwnd), "(标题未知)"
            )
            print(f"关键字 {keyword!r}：✅ 会截 hwnd={hwnd}")
            print(f"           标题：{matched_title}")
    print()
    print("如果上面选中的不是游戏画面，请检查：")
    print("  1. 游戏是否已进入地图（不是登录界面/启动器）")
    print("  2. 是否开着多个 YOUR_CLIENT_TITLE 窗口")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
