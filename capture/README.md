# capture

截图与窗口：Mock / Real 双 Provider + DPI + 跨分辨率 ROI。

## 职责

- 定义 CaptureProvider 抽象（grab / window_info / dpi）。
- 阶段 3 提供 Mock 与 Windows 两种实现。
- 处理 DPI 缩放与跨分辨率 ROI 映射。

## 输入

- 目标窗口标题 / 进程标识。
- ROI 配置与分辨率档案。

## 输出

- `Frame`：`(height, width, 3)` 的 uint8 RGB 帧，带 `source` 与 `captured_at`。
- `WindowInfo`：窗口位置、尺寸、是否可见。
- `DpiInfo`：缩放系数与 DPI 值，含逻辑/物理坐标换算。

## 禁止事项

- 在 capture 内做识别或决策。
- 硬编码本机分辨率 / DPI 假设。
- 引入第三方截图库（mss / pyautogui / PIL.ImageGrab 等）；Windows 实现只用 ctypes + GDI。

## 公开接口

```python
from capture import (
    CaptureProvider,          # 抽象基类：grab / window_info / dpi / close
    MockCaptureProvider,      # 确定性合成图案，供单元测试与 CI
    WindowsCaptureProvider,   # Win32 GDI BitBlt 实现
    is_available,             # 当前平台是否可用 Windows Provider
    find_window_by_title,     # 按标题关键字查找「可截图」窗口（拒绝最小化/屏幕外）
    find_window_by_titles,    # 按候选关键字序列查找
    title_matches,            # 标题是否包含关键字（大小写不敏感，位置不限）
    is_capturable_window,     # 单个 hwnd 是否真的可截图
    list_capturable_windows,  # 列出全部可截图窗口（仅冒烟用）
    DEFAULT_WINDOW_TITLES,    # 默认候选标题关键字（只有 "目标客户端"）
    Frame, Roi, WindowInfo, DpiInfo,
    CaptureError, CaptureNotAvailableError, CaptureRoiError,
    CAPTURE_SOURCE_MOCK, CAPTURE_SOURCE_WINDOWS,
)
```

## 阶段状态

阶段 3：已实现 `provider.py`（抽象 + Frame/Roi/WindowInfo/DpiInfo）、`mock.py`、`windows.py`。
Windows 实现基于 `ctypes` 直接调用 `user32` / `gdi32`，未引入任何第三方截图库。
非 Windows 平台可正常 import，实例化 WindowsCaptureProvider 会抛 `CaptureNotAvailableError`。

### 窗口绑定规则（U1 / U2 修正 + 2026-11-28 假阳性修正）

**默认标题关键字**（`DEFAULT_WINDOW_TITLES`）：

```python
("目标客户端",)
```

**为什么只认 "目标客户端"**：客户端标题带**实时帧率后缀**，实测为
`目标客户端-V1.33 (1.33.27) [33ms]`（方括号里的毫秒数每帧都在变）。
精确匹配和前缀匹配都会随版本/帧率失效，唯一稳定的依据是「标题里包含 目标客户端」。

**匹配规则是「包含」而不是「前缀」**（`title_matches`，大小写不敏感，位置不限）。

**为什么删掉了 目标客户端 / MaplePilot 候选**（本轮修复的假阳性）：
实测候选里带 `"MaplePilot"` 时，前缀匹配命中了
`MaplePilot - 文件资源管理器`（class `CabinetWClass`），
`pytest -m windows_smoke` 因此**通过**了——它证明的是资源管理器能截图，
不是游戏截图链路可用。现在默认候选只剩 "目标客户端"，客户端未运行时冒烟必须 skip。

**同关键字多窗口择优**：实测本机同时存在两个含 "目标客户端" 的窗口：

| hwnd | 标题 | 客户区 |
| --- | --- | --- |
| 1967536 | `目标客户端-V1.33 (1.33.27) [33ms]` | 1280x720（游戏本体） |
| 591444 | `目标客户端 启动器` | 980x640（启动器） |

两者都满足"标题含 目标客户端"。`find_window_by_title` 取**客户区面积最大**的那个
（游戏画面必然比启动器窗口大），而不是 EnumWindows 的第一个——枚举顺序取决于 Z 序，
启动器在前台时它会先被枚举到，只取第一个会绑错窗口。

**可截图窗口判定**（`is_capturable_window`）：

窗口必须同时满足「可见」「未最小化（`IsIconic == False`）」「矩形不在屏幕外」。

> 踩坑记录：只判断 `IsWindowVisible` 是不够的。最小化窗口的 `IsWindowVisible` 仍为 `True`，
> 但 `GetWindowRect` 返回 `(-32000, -32000, 160, 28)`，BitBlt 取到**全黑帧**（std = 0.0）。
> 曾因此让冒烟测试绑定到最小化的 `MaplePilot - TRAE CN` 窗口并断言失败。
> 修复后 `find_window_by_title("MaplePilot")` 对该窗口返回 `None`（实测验证）。

**真实冒烟实测结果**（客户端运行时）：

```
title=目标客户端-V1.33 (1.33.25) [34ms]
hwnd=66834  size=1280x720  visible=True  source=windows
dpi: scale=1.0  dpi=96  aware=True
frame0: shape=(720, 1280, 3) std=83.9118 mean=103.4336 min=0 max=255
frame1: shape=(720, 1280, 3) std=84.0113 mean=104.4546 min=0 max=255
frame2: shape=(720, 1280, 3) std=84.2038 mean=105.4099 min=0 max=255
a==b: False   max|a-b|: 136   unique per channel frame0: [256, 256, 256]
roi 320x180 std=85.1752
```

客户端未运行时冒烟测试**明确跳过**（`pytest.skip`），不退化为「任意窗口」：
本机实测任意窗口的窗口 DC 取帧可能全为黑帧（桌面 DC 正常），
退化成任意窗口只会得到假失败，不能证明任何真实能力。
