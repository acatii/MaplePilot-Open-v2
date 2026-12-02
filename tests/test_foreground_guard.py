"""前台窗口校验与倒计时的测试。

为什么这条必须有测试
====================

"按键打到 PowerShell 上"是一个**只在真机上才会发生、且发生了也不会报错**的 bug。
脚本照样返回 0，报告照样生成，只是所有按键都打错了窗口。

这类 bug 无法靠"跑一遍测试"发现，只能靠**结构守卫**：
断言所有真机按键脚本都在按键前调用了前台校验。

本文件分两部分：
1. `input/foreground.py` 的单元测试（注入假 sleep/echo，完全确定性）；
2. `scripts/` 下真机脚本的结构守卫（AST 检查是否调用了守卫）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


# ---------------------------------------------------------------- 单元测试


class Recorder:
    """记录 sleep 与输出，让倒计时可断言而不真的等 5 秒。"""

    def __init__(self) -> None:
        self.slept: list[float] = []
        self.lines: list[str] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def echo(self, text: str) -> None:
        self.lines.append(text)


def test_countdown_prints_each_second(monkeypatch) -> None:
    """倒计时必须逐秒打印，用户才知道还剩几秒（否则以为脚本卡死）。"""
    from input import foreground

    recorder = Recorder()
    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 123)
    monkeypatch.setattr(foreground, "foreground_matches", lambda h, k: (True, "YOUR_CLIENT_TITLE"))
    ok, detail = foreground.countdown_then_verify(
        123, "YOUR_CLIENT_TITLE", seconds=5, sleep=recorder.sleep, echo=recorder.echo
    )
    assert ok is True
    assert detail["countdown_seconds"] == 5
    # 必须 sleep 满 5 秒，且是 5 次 1 秒（逐秒打印）。
    assert recorder.slept == [1.0] * 5
    joined = "\n".join(recorder.lines)
    for mark in ("5...", "4...", "3...", "2...", "1...", "开始"):
        assert mark in joined, f"倒计时缺少 {mark}"


def test_countdown_aborts_when_not_foreground(monkeypatch) -> None:
    """前台不是游戏时必须返回 False，调用方据此中止。"""
    from input import foreground

    recorder = Recorder()
    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 999)
    monkeypatch.setattr(
        foreground, "foreground_matches", lambda h, k: (False, "Windows PowerShell")
    )
    ok, detail = foreground.countdown_then_verify(
        123, "YOUR_CLIENT_TITLE", seconds=1, sleep=recorder.sleep, echo=recorder.echo
    )
    assert ok is False
    assert detail["foreground_title"] == "Windows PowerShell"
    assert detail["matched"] is False


def test_countdown_aborts_when_no_foreground_window(monkeypatch) -> None:
    """拿不到前台句柄时也必须中止，不猜、不默认放行。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: None)
    ok, detail = foreground.countdown_then_verify(
        123, "YOUR_CLIENT_TITLE", seconds=1, sleep=lambda s: None, echo=lambda s: None
    )
    assert ok is False
    assert detail["foreground_hwnd"] is None


def test_skip_flag_skips_countdown_but_still_verifies(monkeypatch) -> None:
    """--no-wait 跳过倒计时，但**仍要**校验前台（不能连安全检查一起跳过）。"""
    from input import foreground

    recorder = Recorder()
    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 999)
    monkeypatch.setattr(foreground, "foreground_matches", lambda h, k: (False, "cmd"))
    ok, detail = foreground.countdown_then_verify(
        123, "YOUR_CLIENT_TITLE", seconds=5, skip=True, sleep=recorder.sleep, echo=recorder.echo
    )
    assert recorder.slept == [], "skip 时不该倒计时"
    assert ok is False, "skip 时仍必须校验前台"
    assert detail["countdown_seconds"] == 0


def test_abort_message_contains_diagnostics() -> None:
    """中止提示必须给出目标窗口与当时前台，用户才知道怎么修。"""
    from input.foreground import abort_message

    text = abort_message({"target_hwnd": 42, "foreground_title": "PowerShell"})
    assert "未检测到游戏窗口在前台" in text
    assert "42" in text
    assert "PowerShell" in text


def test_foreground_matches_by_handle(monkeypatch) -> None:
    """句柄相同即匹配（最严格判定）。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 777)
    monkeypatch.setattr(foreground, "get_window_title", lambda h: "YOUR_CLIENT_TITLE-V1.33")
    matched, title = foreground.foreground_matches(777, "YOUR_CLIENT_TITLE")
    assert matched is True
    assert title == "YOUR_CLIENT_TITLE-V1.33"


def test_foreground_matches_by_title_when_handle_differs(monkeypatch) -> None:
    """句柄不同但标题含关键字时也算匹配（窗口重建句柄的情况）。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 888)
    monkeypatch.setattr(
        foreground, "get_window_title", lambda h: "YOUR_CLIENT_TITLE-V1.33 (1.33.27)"
    )
    matched, _title = foreground.foreground_matches(777, "YOUR_CLIENT_TITLE")
    assert matched is True


def test_foreground_matches_rejects_other_window(monkeypatch) -> None:
    """前台是别的窗口时必须不匹配。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 888)
    monkeypatch.setattr(foreground, "get_window_title", lambda h: "Windows PowerShell")
    matched, title = foreground.foreground_matches(777, "YOUR_CLIENT_TITLE")
    assert matched is False
    assert title == "Windows PowerShell"


def test_foreground_matches_is_case_insensitive(monkeypatch) -> None:
    """标题匹配大小写不敏感（游戏标题可能大小写不定）。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 888)
    monkeypatch.setattr(foreground, "get_window_title", lambda h: "your_client_title-v1.33")
    matched, _ = foreground.foreground_matches(777, "YOUR_CLIENT_TITLE")
    assert matched is True


def test_empty_keyword_does_not_match_everything(monkeypatch) -> None:
    """关键字为空时不能"匹配一切"——那等于关掉保护。"""
    from input import foreground

    monkeypatch.setattr(foreground, "get_foreground_hwnd", lambda: 888)
    monkeypatch.setattr(foreground, "get_window_title", lambda h: "anything")
    matched, _ = foreground.foreground_matches(777, "")
    assert matched is False


# ---------------------------------------------------------------- 结构守卫


def _calls_in(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
    return names


#: 会真机按键的脚本 -> 必须在按键前调用前台校验。
#: run_route_probe / standalone_input_probe 自带 is_foreground 检查，单独断言。
PROBES_REQUIRING_GUARD = (
    "down_key_probe.py",
    "run_closed_loop_probe.py",
    "random_walk_probe.py",
    # 截图脚本也必须校验前台：截图截的是前台窗口，
    # 游戏在后台时截到的是别的窗口，会让"识别失败"变成假象。
    "capture_diagnose.py",
    # 说明：小地图量取工具已统一到 tools/minimap_box.py（原 scripts/ 版
    # 依赖 cv2.imshow 等 GUI API，headless 环境不可用，已删除）。
    # 它不做交互、不按键，且用 WindowsCaptureProvider 按标题绑定窗口句柄截图，
    # 后台窗口也能截到正确画面，因此不需要前台校验。
)


@pytest.mark.parametrize("name", PROBES_REQUIRING_GUARD)
def test_probe_calls_foreground_guard(name: str) -> None:
    """真机脚本必须调用前台校验，否则按键会打进错误的窗口。"""
    tree = ast.parse((SCRIPTS / name).read_text(encoding="utf-8"))
    calls = _calls_in(tree)
    # 允许两种写法：
    #   - prepare_capture：统一入口（回车 + 倒计时 + 前台校验三步合一）
    #   - countdown_then_verify：直接调倒计时校验
    # prepare_capture 是后来加的统一入口，目的是让"漏掉前置步骤"不再可能发生。
    assert "prepare_capture" in calls or "countdown_then_verify" in calls, (
        f"{name} 未调用前台校验（prepare_capture / countdown_then_verify）；"
        "用户敲回车后窗口还在 PowerShell 上，按键会全部打错地方"
    )


@pytest.mark.parametrize("name", PROBES_REQUIRING_GUARD)
def test_probe_aborts_when_guard_fails(name: str) -> None:
    """守卫返回 False 时必须有中止路径（不能只调用不检查）。"""
    source = (SCRIPTS / name).read_text(encoding="utf-8")
    tree = ast.parse(source)
    # 必须出现 if not ok: 这类判断，且分支里 return 一个退出码。
    has_check = any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and any(isinstance(n, ast.Return) for n in ast.walk(node))
        for node in ast.walk(tree)
    )
    assert has_check, f"{name} 调用了前台校验但没有据此中止"


def test_foreground_guard_is_shared_not_duplicated() -> None:
    """守卫必须是**共享实现**，不能在每个脚本里各写一份。

    各写一份的后果：改了一处忘了另一处，迟早漂移成不同行为。
    """
    for name in PROBES_REQUIRING_GUARD:
        source = (SCRIPTS / name).read_text(encoding="utf-8")
        assert "from input.foreground import" in source, (
            f"{name} 未从 input.foreground 导入守卫"
        )
        assert "GetForegroundWindow" not in source, (
            f"{name} 自己写了 GetForegroundWindow 调用；应复用 input.foreground"
        )
