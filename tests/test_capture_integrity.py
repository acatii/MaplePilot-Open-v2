"""截图链路正确性测试：通道顺序 + 纯客户区（2026-11-28 真机事故）。

两个致命 bug
============

**1. 通道反色**
cv2.imencode 按 BGR 解释输入，而 Frame.data 是 RGB。
直接喂进去会把红蓝对调：游戏里的黄色角色点在 PNG 里变成蓝色。
危害不是"图不好看"——所有基于诊断图的肉眼判断全部作废，
而且会让人误以为是识别算法抓错了颜色。

**2. 截图含标题栏**
用 GetWindowDC + BitBlt(0,0) 截的是"整个窗口"（含标题栏/边框），
实测非客户区 dy=26：顶部 26 行是标题栏残影，底部 26 行状态栏被切掉。
画面整体下移，小地图位置随之偏移，标定与检测全部受影响。
"""
from __future__ import annotations

import numpy as np
import pytest

from perception.frame_io import save_frame


def test_save_frame_preserves_rgb_order(tmp_path) -> None:
    """**核心**：RGB 数组存成 PNG 后，颜色必须与人眼看到的一致。

    用一个不可能看错的颜色（纯红）验证：存出来还必须是纯红。
    如果通道被调换，读回来会是纯蓝——这正是真机事故的表现。
    """
    pil = pytest.importorskip("PIL.Image")
    arr = np.zeros((20, 20, 3), dtype=np.uint8)
    arr[:, :] = (255, 0, 0)  # RGB 纯红

    target = tmp_path / "red.png"
    assert save_frame(arr, target) is True

    back = np.array(pil.open(target).convert("RGB"))
    assert tuple(back[10, 10]) == (255, 0, 0), (
        f"通道被调换：输入 RGB(255,0,0)，存回来是 {tuple(back[10,10])}"
    )


def test_save_frame_yellow_stays_yellow(tmp_path) -> None:
    """黄色必须还是黄色（角色标记的真实颜色）。"""
    pil = pytest.importorskip("PIL.Image")
    arr = np.zeros((20, 20, 3), dtype=np.uint8)
    arr[:, :] = (238, 234, 4)  # 实测角色黄 RGB

    target = tmp_path / "yellow.png"
    assert save_frame(arr, target) is True

    back = np.array(pil.open(target).convert("RGB"))
    r, g, b = back[10, 10]
    assert r > 200 and g > 200 and b < 60, (
        f"黄色被存歪了：RGB=({r},{g},{b})，应为黄色（R/G 高、B 低）"
    )


def test_save_frame_blue_stays_blue(tmp_path) -> None:
    """反向验证：蓝色不能被存成黄色。"""
    pil = pytest.importorskip("PIL.Image")
    arr = np.zeros((20, 20, 3), dtype=np.uint8)
    arr[:, :] = (0, 0, 255)  # RGB 纯蓝

    target = tmp_path / "blue.png"
    assert save_frame(arr, target) is True

    back = np.array(pil.open(target).convert("RGB"))
    assert tuple(back[10, 10]) == (0, 0, 255)


def test_capture_uses_getdc_not_windowdc() -> None:
    """**核心**：截图必须用 GetDC（客户区），不能用 GetWindowDC（整窗）。

    GetWindowDC 的原点在整个窗口左上角，BitBlt(0,0) 会把标题栏一起截进来，
    导致画面下移、底部状态栏被切掉。
    """
    import ast
    from pathlib import Path

    source = Path("capture/windows.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    # 用 AST 只看**真实代码**里的属性访问，docstring/注释里的说明文字不算。
    attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)

    assert "GetDC" in attrs, "应使用 GetDC 获取客户区 DC"
    assert "GetWindowDC" not in attrs, (
        "仍在使用 GetWindowDC：它返回整窗 DC（含标题栏），"
        "BitBlt(0,0) 会把标题栏截进来、把底部状态栏切掉"
    )


def test_capture_dimensions_match_client_rect() -> None:
    """截出来的尺寸必须等于 GetClientRect 的客户区尺寸。"""
    ctypes = pytest.importorskip("ctypes")
    from ctypes import wintypes

    from capture.windows import WindowsCaptureProvider

    try:
        cap = WindowsCaptureProvider()
    except Exception:
        pytest.skip("当前环境没有可截图的游戏窗口")
    try:
        info = cap.window_info()
        frame = cap.grab()
    finally:
        cap.close()

    assert frame.data.shape[1] == info.width, (
        f"帧宽 {frame.data.shape[1]} != 客户区宽 {info.width}"
    )
    assert frame.data.shape[0] == info.height, (
        f"帧高 {frame.data.shape[0]} != 客户区高 {info.height}"
    )

    user32 = ctypes.WinDLL("user32")
    rect = wintypes.RECT()
    user32.GetClientRect(info.hwnd, ctypes.byref(rect))
    client_w = rect.right - rect.left
    client_h = rect.bottom - rect.top
    assert frame.data.shape[1] == client_w
    assert frame.data.shape[0] == client_h
