"""前台窗口检测：按键前确认游戏真的在前台。

为什么需要这个模块
==================

真机探针最容易犯的低级错误是**按键打到错误的窗口上**。

场景：用户在管理员 PowerShell 里运行探针，脚本打印"按回车开始"，
用户按了回车——**此时前台窗口是 PowerShell，不是游戏**。
脚本立刻开始按键，结果所有按键都打进了 PowerShell 命令行。

危害不只是"测试没效果"：
- 在 PowerShell 里按下 `d`、`z`、`2` 会往命令行里输入字符；
- 按下 `Up`/`Down` 会在命令历史里翻找；
- 若命令行恰好处于某种交互状态，甚至可能触发意外命令。

所以按键前必须**主动确认前台窗口是目标游戏窗口**，不是就中止。

设计取舍
========

**只读不写**：本模块只查询前台窗口句柄与标题，不调用任何会改变窗口状态的 API
（不 SetForegroundWindow、不 ShowWindow）。理由是"帮用户抢焦点"会让
"我按了回车但没切窗口"这个真实问题被掩盖掉，用户永远学不会正确姿势。

**失败要显式**：拿不到句柄、拿不到标题时返回 `None` 或空串，
由调用方决定中止——不猜、不默认放行。
"""

from __future__ import annotations

import ctypes
import logging
import time as _time
from collections.abc import Callable
from ctypes import wintypes
from typing import Final

LOGGER = logging.getLogger(__name__)

#: 读取窗口标题的最大长度（字符）。YOUR_CLIENT_TITLE 标题实测约 40 字符，留足余量。
MAX_TITLE_CHARS: Final[int] = 512


def _user32() -> ctypes.WinDLL:
    """按需加载 user32，避免模块导入期就依赖 Windows。"""
    return ctypes.WinDLL("user32", use_last_error=True)


def get_foreground_hwnd() -> int | None:
    """返回当前前台窗口句柄；拿不到时返回 None。

    注意：句柄 0 表示"没有前台窗口"（如锁屏瞬间），也归为 None。
    """
    try:
        user32 = _user32()
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        hwnd = user32.GetForegroundWindow()
    except (OSError, AttributeError) as exc:
        LOGGER.warning("读取前台窗口句柄失败：%s", exc)
        return None
    if not hwnd:
        return None
    return int(hwnd)


def get_window_title(hwnd: int) -> str:
    """读取窗口标题；失败时返回空串（不抛错，让调用方按"没匹配上"处理）。"""
    try:
        user32 = _user32()
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        length = int(user32.GetWindowTextLengthW(wintypes.HWND(hwnd)))
    except (OSError, AttributeError) as exc:
        LOGGER.warning("读取窗口标题长度失败（hwnd=%s）：%s", hwnd, exc)
        return ""
    if length <= 0:
        return ""
    length = min(length, MAX_TITLE_CHARS)
    buffer = ctypes.create_unicode_buffer(length + 1)
    try:
        user32.GetWindowTextW.argtypes = [
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        ]
        written = int(user32.GetWindowTextW(wintypes.HWND(hwnd), buffer, length + 1))
    except (OSError, AttributeError) as exc:
        LOGGER.warning("读取窗口标题失败（hwnd=%s）：%s", hwnd, exc)
        return ""
    if written <= 0:
        return ""
    return buffer.value


def is_foreground(hwnd: int) -> bool:
    """给定窗口句柄当前是否在前台。"""
    current = get_foreground_hwnd()
    return current is not None and current == int(hwnd)


def foreground_matches(hwnd: int, keyword: str) -> tuple[bool, str]:
    """前台窗口是否就是目标窗口。

    返回 `(是否匹配, 前台窗口标题)`。第二个值即使不匹配也要返回，
    因为"当前前台是 XX"是用户排错时最需要的信息。

    判定方式：先比句柄（最严格），句柄不等时再看前台窗口标题是否包含关键字。
    为什么要看标题而不是只比句柄：用户可能开着重名窗口，
    或者游戏窗口重建过句柄——标题包含关键字说明"前台确实是游戏"，
    这时按下去是安全的。
    """
    current = get_foreground_hwnd()
    if current is None:
        return False, ""
    title = get_window_title(current)
    if current == int(hwnd):
        return True, title
    if keyword and keyword.strip() and keyword.strip().lower() in title.lower():
        return True, title
    return False, title


def countdown_then_verify(
    target_hwnd: int,
    keyword: str,
    *,
    seconds: int = 5,
    skip: bool = False,
    sleep: Callable[[float], None] | None = None,
    echo: Callable[[str], None] | None = print,
) -> tuple[bool, dict[str, object]]:
    """倒计时等用户切窗口，然后校验前台是不是目标窗口。

    这是**所有真机按键脚本的强制前置步骤**，因此放在本模块统一实现，
    避免每个脚本各写一份、写着写着就漏了。

    为什么必须有倒计时：用户在 PowerShell 里敲回车时，前台窗口是 PowerShell。
    不等待就按键，按键全部打进命令行——轻则测试无效，重则在命令行里
    敲进 `d`、`z`、`2` 这类字符，甚至触发意外的历史命令。

    返回 `(是否通过, 诊断信息)`。诊断信息会写进报告，便于事后复盘
    "当时前台到底是什么"。

    参数
    ----
    sleep / echo:
        可注入，测试时换成假实现即可断言"倒计时了几秒、打印了什么"。
    """
    sleeper = sleep if sleep is not None else _time.sleep
    writer = echo if echo is not None else print
    detail: dict[str, object] = {
        "target_hwnd": target_hwnd,
        "keyword": keyword,
        "countdown_seconds": 0 if skip else seconds,
        "foreground_hwnd": None,
        "foreground_title": None,
        "matched": False,
    }
    if not skip:
        writer("=" * 70)
        writer(f"⚠️  请在 {seconds} 秒内将游戏窗口切到前台！")
        for remaining in range(seconds, 0, -1):
            writer(f"    {remaining}...")
            sleeper(1.0)
        writer("    开始！")
        writer("=" * 70)

    hwnd = get_foreground_hwnd()
    detail["foreground_hwnd"] = hwnd
    if hwnd is None:
        return False, detail
    matched, title = foreground_matches(target_hwnd, keyword)
    detail["foreground_title"] = title
    detail["matched"] = matched
    return matched, detail


def prepare_capture(
    window_hwnd: int | None,
    keyword: str,
    *,
    seconds: int = 5,
    skip: bool = False,
    wait_for_enter: bool = True,
    sleep: Callable[[float], None] | None = None,
    echo: Callable[[str], None] | None = print,
) -> tuple[bool, dict[str, object]]:
    """**截图/按键前的统一前置步骤**：回车确认 -> 倒计时 -> 前台校验。

    为什么把这三步合成一个函数
    ==========================

    2026-11-28 真机事故：`scripts/capture_diagnose.py` 和
    `run_closed_loop_probe.py --dry-run` 都**没有**做前台确认就截图，
    结果截到的是 PowerShell 黑屏，然后白框检测当然找不到小地图。

    这类 bug 的根源不是"某处写错了"，而是**每个脚本各写一份前置逻辑**，
    写着写着就漏了。所以把流程固化成唯一入口：
    任何要截图的脚本都调它，漏不掉。

    为什么截图也要前台确认（不只是按键）：
    截图截的是**前台窗口**。游戏在后台时截到的是别的窗口，
    检测必然失败，而失败信息会误导人以为是"识别算法不行"。
    实测就是这么被误导的——花了整整一轮去查阈值。

    参数
    ----
    window_hwnd:
        目标窗口句柄。为 None 时仍会校验（只校验关键词）。
    keyword:
        窗口标题关键词（如 "YOUR_CLIENT_TITLE"）。空字符串表示不校验标题。
    wait_for_enter:
        是否先等用户按回车。无人值守场景传 False。
    """
    sleeper = sleep if sleep is not None else _time.sleep
    writer = echo if echo is not None else print

    if wait_for_enter and not skip:
        writer("即将截图。请先把游戏窗口准备好。")
        writer("按【回车】后会有 5 秒倒计时供你切换到游戏窗口。")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            return False, {
                "cancelled": True,
                "target_hwnd": window_hwnd,
                "keyword": keyword,
                "countdown_seconds": 0,
                "foreground_hwnd": None,
                "foreground_title": None,
                "matched": False,
            }

    ok, detail = countdown_then_verify(
        window_hwnd if window_hwnd is not None else 0,
        keyword,
        seconds=seconds,
        skip=skip,
        sleep=sleeper,
        echo=writer,
    )
    detail["cancelled"] = False
    return ok, detail


def abort_message(detail: dict[str, object]) -> str:
    """前台校验失败时的统一提示文本。"""
    lines = [
        "未检测到游戏窗口在前台，测试中止，请重试。",
        f"  目标窗口 hwnd：{detail.get('target_hwnd')}",
        f"  当时前台标题：{detail.get('foreground_title') or '未知'}",
        "  请重新运行，并在倒计时结束前把游戏窗口切到前台。",
    ]
    return "\n".join(lines)


__all__ = [
    "MAX_TITLE_CHARS",
    "abort_message",
    "countdown_then_verify",
    "foreground_matches",
    "get_foreground_hwnd",
    "get_window_title",
    "is_foreground",
]
