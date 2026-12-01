"""独立输入探针：供**管理员** PowerShell 手动执行，不依赖 DSH 运行器。

背景（实测，非推测）
    YOUR_CLIENT_TITLE以 High 完整性（S-1-16-12288）运行，而 DSH 沙箱内的 agent 被降到
    Low（S-1-16-4096）。Windows UIPI 规定「低完整性进程不得向高完整性窗口注入输入」，
    且注入被拦截时系统既不设置错误码也不让调用方从返回值看出来。因此沙箱内无法
    验证真实输入链路，改为「内外联动」：由用户手动在管理员 PowerShell 里执行本脚本，
    脚本自己先做完整性前置判定，只有确认本进程为 High/System 才继续。

用法
    # 必须：以「管理员身份运行」的 PowerShell
    cd <仓库根目录>
    .venv\\Scripts\\python.exe scripts\\standalone_input_probe.py

    证据（输入前后的 npy 与 png）默认写入 .tmp/standalone_probe/，可用 --out 改目录。

安全边界（硬编码，不提供放宽用的命令行开关）
    - 只按 1 次、只按 right 键、按住 0.45 秒；MAX_ACTIONS = 1。
    - 前置判定不通过时一个键都不按。
    - 按键前再次确认目标窗口是前台窗口，否则取消。
    - 所有输入经 InputBackend（SoftwareInputBackend），finally 里无条件 stop()。

退出码
    0  角色发生位移：真实输入链路生效
    2  前置条件不满足（本进程完整性不是 High/System，或目标窗口完整性更高）
    3  找不到可截图窗口 / 抢焦点失败 / 按键前焦点丢失
    4  注入成功但画面无变化（未移动）
    5  位移检测器不可靠（基线定位失败或合成自检未通过）
    9  底层注入被系统拒绝（InputInjectionError）
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
import time
import zlib
from ctypes import wintypes
from pathlib import Path

import numpy as np

# 允许直接以 `python scripts/xxx.py` 运行：把仓库根目录放进 sys.path，
# 这样 capture / input / behavior / perception / safety 才能被导入。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior.input_humanizer import (  # noqa: E402
    BehaviorProfile,
    InputHumanizer,
    Keystroke,
    plan_to_bytes,
)
from behavior.random_source import RandomSource  # noqa: E402
from capture.provider import (  # noqa: E402
    CaptureNotAvailableError,
    CaptureProvider,
    Frame,
    WindowInfo,
)
from capture.windows import WindowsCaptureProvider  # noqa: E402
from core.config import load_config  # noqa: E402
from input.backend import InputBackend, InputInjectionError, ScreenBounds  # noqa: E402
from loop.wiring import wire_runtime  # noqa: E402
from perception.template import Template, TemplateMatcher  # noqa: E402
from safety.validator import (  # noqa: E402
    InputAction,
    SafetyViolation,
)

# ---------- 退出码 ----------
EXIT_MOVED = 0
EXIT_PRECONDITION = 2
EXIT_NO_WINDOW = 3
EXIT_NOT_MOVED = 4
EXIT_DETECTOR_UNRELIABLE = 5
EXIT_INJECTION_BLOCKED = 9

# ---------- 安全常量：不可从命令行放宽 ----------
KEY = "right"
HOLD_SECONDS = 0.45
MAX_ACTIONS = 1
SEED = 20261104
MOVE_THRESHOLD_PX = 8

# ---------- 采集节奏 ----------
BASELINE_FRAMES = 5
POST_FRAMES = 6
BASELINE_INTERVAL = 0.30
POST_INTERVAL = 0.28
FOCUS_SETTLE = 0.35

# ---------- 区域：以历史实测帧 1280x720 为基准，用比例表达以适配其他分辨率 ----------
_BASE_WIDTH = 1280
_BASE_HEIGHT = 720
#: 角色本体区域 (y0, y1, x0, x1)；在 1280x720 上等于 y 395..500 / x 310..400。
CHARACTER_REGION = (
    395 / _BASE_HEIGHT,
    500 / _BASE_HEIGHT,
    310 / _BASE_WIDTH,
    400 / _BASE_WIDTH,
)
#: 背景区域 (y0, y1, x0, x1)；在 1280x720 上等于 y 100..650 / x 300..1270。
BACKGROUND_REGION = (
    100 / _BASE_HEIGHT,
    650 / _BASE_HEIGHT,
    300 / _BASE_WIDTH,
    1270 / _BASE_WIDTH,
)
#: 合成位移自检的偏移量（像素）。
SELFTEST_OFFSETS = (10, 20, 40, 60)
#: 基线定位允许的漂移上限（像素）。
BASELINE_MAX_DRIFT = 2
#: 自检允许的定位误差（像素）。
SELFTEST_TOLERANCE = 4

# ---------- 完整性级别 ----------
INTEGRITY_LABELS: dict[str, str] = {
    "S-1-16-0": "Untrusted",
    "S-1-16-4096": "Low",
    "S-1-16-8192": "Medium",
    "S-1-16-12288": "High",
    "S-1-16-16384": "System",
    "S-1-16-20480": "Protected",
}
#: 级别高低排序，用于「本进程必须不低于目标窗口」的比较。
INTEGRITY_RANK: dict[str, int] = {
    "Untrusted": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "System": 4,
    "Protected": 5,
}
#: 允许执行注入的最低级别（目标窗口是 High）。
INJECTABLE_LEVELS: frozenset[str] = frozenset({"High", "System", "Protected"})

#: TokenIntegrityLevel 的枚举值。
_TOKEN_INTEGRITY_LEVEL = 25
#: 读取令牌需要的最小权限：TOKEN_QUERY。
_TOKEN_QUERY = 0x0008
#: PROCESS_QUERY_LIMITED_INFORMATION，可跨完整性级别查询。
_PROCESS_QUERY_LIMITED = 0x1000
#: GetCurrentProcess 的约定入参（pid 0 表示本进程）。
_SELF_PID = 0


class ProbeError(RuntimeError):
    """探针前置条件不满足或某一步失败；exit_code 决定进程退出码。"""

    def __init__(self, exit_code: int, message: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class _SidAndAttributes(ctypes.Structure):
    """SID_AND_ATTRIBUTES。"""

    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


class _TokenMandatoryLabel(ctypes.Structure):
    """TOKEN_MANDATORY_LABEL，TokenIntegrityLevel 的返回结构。"""

    _fields_ = [("Label", _SidAndAttributes)]


def _kernel32() -> ctypes.WinDLL:
    """延迟加载 kernel32（导入期不触碰 Win32，保证非 Windows 平台可 import）。"""
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _advapi32() -> ctypes.WinDLL:
    """延迟加载 advapi32。"""
    return ctypes.WinDLL("advapi32", use_last_error=True)


def _user32() -> ctypes.WinDLL:
    """延迟加载 user32。"""
    return ctypes.WinDLL("user32", use_last_error=True)


def classify_integrity_sid(sid: str) -> str:
    """把完整性 SID 字符串映射为可读级别名；未知 SID 原样返回（不猜测）。"""
    return INTEGRITY_LABELS.get(sid, sid)


def _integrity_from_token(advapi32: ctypes.WinDLL, token: int) -> tuple[str, str]:
    """读取令牌的完整性级别，返回 (SID 字符串, 级别名)。"""
    size = wintypes.DWORD()
    advapi32.GetTokenInformation(token, _TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(size))
    if size.value == 0:
        raise ProbeError(EXIT_PRECONDITION, "GetTokenInformation(TokenIntegrityLevel) 未返回长度")
    buffer = (ctypes.c_ubyte * size.value)()
    ok = advapi32.GetTokenInformation(
        token,
        _TOKEN_INTEGRITY_LEVEL,
        ctypes.cast(buffer, ctypes.c_void_p),
        size.value,
        ctypes.byref(size),
    )
    if not ok:
        raise ProbeError(
            EXIT_PRECONDITION,
            f"读取完整性级别失败，错误码 {ctypes.get_last_error()}",
        )
    label = ctypes.cast(buffer, ctypes.POINTER(_TokenMandatoryLabel)).contents
    raw = ctypes.c_wchar_p()
    if not advapi32.ConvertSidToStringSidW(label.Label.Sid, ctypes.byref(raw)):
        raise ProbeError(EXIT_PRECONDITION, "完整性 SID 转字符串失败")
    sid = str(raw.value)
    return sid, classify_integrity_sid(sid)


def read_token_integrity(pid: int) -> tuple[str, str]:
    """读取指定进程的完整性级别，返回 (SID 字符串, 级别名)；pid=0 表示本进程。"""
    if sys.platform != "win32":
        raise ProbeError(EXIT_PRECONDITION, f"本脚本仅支持 Windows，当前平台 {sys.platform!r}")
    kernel32 = _kernel32()
    advapi32 = _advapi32()
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]

    owned = pid != _SELF_PID
    handle = kernel32.GetCurrentProcess() if pid == _SELF_PID else None
    if handle is None:
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED, False, pid)
    if not handle:
        raise ProbeError(
            EXIT_PRECONDITION,
            f"OpenProcess 失败：pid={pid}，错误码 {ctypes.get_last_error()}",
        )
    token = wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(handle, _TOKEN_QUERY, ctypes.byref(token)):
            raise ProbeError(
                EXIT_PRECONDITION,
                f"OpenProcessToken 失败：pid={pid}，错误码 {ctypes.get_last_error()}"
                "（目标完整性级别高于本进程）",
            )
        return _integrity_from_token(advapi32, token)
    finally:
        if token:
            kernel32.CloseHandle(token)
        if owned:
            kernel32.CloseHandle(handle)


def _window_pid(hwnd: int) -> int:
    """取窗口所属进程 id。"""
    pid = wintypes.DWORD()
    _user32().GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def check_precondition(hwnd: int) -> dict[str, object]:
    """完整性前置判定：本进程必须达到可注入级别，且不低于目标窗口。

    不满足即抛 ProbeError（此时尚未按任何键）。
    """
    sid, level = read_token_integrity(_SELF_PID)
    facts: dict[str, object] = {"agent_integrity_sid": sid, "agent_integrity": level}
    if level not in INJECTABLE_LEVELS:
        raise ProbeError(
            EXIT_PRECONDITION,
            f"前置判定失败：本进程完整性为 {level}（{sid}），未达到 High。"
            "请用「以管理员身份运行」的 PowerShell 启动本脚本；本次未按任何键。",
        )
    target_sid, target_level = read_token_integrity(_window_pid(hwnd))
    facts["game_integrity_sid"] = target_sid
    facts["game_integrity"] = target_level
    if INTEGRITY_RANK.get(target_level, 99) > INTEGRITY_RANK.get(level, -1):
        raise ProbeError(
            EXIT_PRECONDITION,
            f"前置判定失败：目标窗口完整性 {target_level} 高于本进程 {level}，"
            "UIPI 会丢弃注入事件；本次未按任何键。",
        )
    return facts


def is_foreground(hwnd: int) -> bool:
    """当前前台窗口是否为目标窗口。"""
    return int(_user32().GetForegroundWindow()) == int(hwnd)


def focus_window(hwnd: int) -> bool:
    """把目标窗口置前，并返回它当前是否真的是前台窗口。"""
    user32 = _user32()
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    time.sleep(FOCUS_SETTLE)
    return is_foreground(hwnd)


def _region(
    ratios: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """把 (y0, y1, x0, x1) 比例换算成像素区域，并夹在帧边界内。"""
    y0, y1, x0, x1 = ratios
    top = max(0, min(height - 1, int(round(y0 * height))))
    bottom = max(top + 1, min(height, int(round(y1 * height))))
    left = max(0, min(width - 1, int(round(x0 * width))))
    right = max(left + 1, min(width, int(round(x1 * width))))
    return top, bottom, left, right


def grab_frames(provider: CaptureProvider, count: int, interval: float) -> list[Frame]:
    """连续截取 count 帧，帧间等待 interval 秒。"""
    frames: list[Frame] = []
    for _ in range(count):
        frames.append(provider.grab())
        time.sleep(interval)
    return frames


def locate(frame: Frame, template: Template) -> tuple[int, int, float] | None:
    """在整帧中定位角色，返回 (x, y, confidence)；定位不到返回 None。"""
    hits = TemplateMatcher(min_confidence=0.0).match(frame, template)
    if not hits:
        return None
    x, y = hits[0].bbox.as_tuple()[:2]
    return int(x), int(y), float(hits[0].confidence)


def detector_selftest(
    frame: Frame, template: Template, region: tuple[int, int, int, int]
) -> list[dict[str, object]]:
    """合成位移自检：把角色区域整体平移 offset 像素，检测器必须能检出。"""
    top, bottom, left, right = region
    results: list[dict[str, object]] = []
    for offset in SELFTEST_OFFSETS:
        simulated = frame.data.copy()
        simulated[top:bottom, left:right] = frame.data[top:bottom, left - offset : right - offset]
        simulated[top:bottom, left + offset : right + offset] = frame.data[top:bottom, left:right]
        located = locate(Frame(data=simulated, source=frame.source, captured_at=frame.captured_at),
                         template)
        got_x = None if located is None else located[0]
        results.append(
            {
                "expected_x": left + offset,
                "got_x": got_x,
                "ok": got_x is not None and abs(got_x - (left + offset)) <= SELFTEST_TOLERANCE,
            }
        )
    return results


def build_plan() -> list[Keystroke]:
    """用 InputHumanizer 生成「按 right 键 0.45 秒」的单步动作计划。

    关闭所有随机波动（sigma=0、micro_pause_probability=0），使时长确定可断言。
    """
    profile = BehaviorProfile(
        name="standalone-probe",
        key_hold_base=HOLD_SECONDS,
        key_hold_sigma=0.0,
        key_interval_base=0.0,
        key_interval_sigma=0.0,
        reaction_median=0.30,
        reaction_sigma=0.0,
        micro_pause_probability=0.0,
    )
    humanizer = InputHumanizer(profile=profile, random_source=RandomSource(SEED))
    plan = humanizer.keystroke_plan([KEY])
    if len(plan) != 1:
        raise ProbeError(EXIT_PRECONDITION, f"动作计划必须恰好 1 步，实际 {len(plan)}")
    if plan[0].key != KEY:
        raise ProbeError(EXIT_PRECONDITION, f"动作键必须是 {KEY}，实际 {plan[0].key}")
    if plan[0].hold_duration != HOLD_SECONDS:
        raise ProbeError(
            EXIT_PRECONDITION,
            f"按住时长必须是 {HOLD_SECONDS} 秒，实际 {plan[0].hold_duration}",
        )
    return plan


def execute_action(
    hwnd: int, bounds: ScreenBounds, plan: list[Keystroke], report: dict[str, object]
) -> None:
    """经 InputBackend 执行唯一一次按键；失败抛 ProbeError，收尾必定 stop()。"""
    # 装配统一走 loop.wiring（AGENTS.md 3.4：不留手写装配的后门）。
    # 注意：本探针的速率上限由配置决定，不再是硬编码的 6 次/秒；
    # 配置的硬上限 12 仍然生效，且本探针只按 1 次，实际不会触及限流。
    wiring = wire_runtime(load_config(), bounds=bounds)
    validator = wiring.validator
    backend: InputBackend = wiring.backend
    executed = 0
    try:
        if not is_foreground(hwnd):
            raise ProbeError(EXIT_NO_WINDOW, "按键前前台窗口已不是目标窗口，取消输入")
        step = plan[0]
        time.sleep(step.delay_before)
        validator.enforce(InputAction(kind="press", key=step.key))
        backend.press(step.key)
        executed += 1
        time.sleep(step.hold_duration)
        backend.release(step.key)
        if step.micro_pause > 0:
            time.sleep(step.micro_pause)
    except InputInjectionError as exc:
        report["injection_error"] = str(exc)
        raise ProbeError(EXIT_INJECTION_BLOCKED, f"注入被系统拒绝：{exc}") from exc
    except SafetyViolation as exc:
        report["safety_violation"] = str(exc)
        raise ProbeError(EXIT_PRECONDITION, f"输入被安全护栏拦截：{exc}") from exc
    finally:
        backend.stop()
        report["actions_executed"] = executed
        report["backend_stopped"] = backend.stopped
    if executed > MAX_ACTIONS:
        raise ProbeError(
            EXIT_PRECONDITION, f"实际执行 {executed} 次，超出安全上限 {MAX_ACTIONS}"
        )


def _collect_baseline(
    provider: CaptureProvider, report: dict[str, object], bounds: ScreenBounds
) -> tuple[list[Frame], Template]:
    """静止连拍建立基线，并校验定位稳定与合成位移可检出。"""
    frames = grab_frames(provider, BASELINE_FRAMES, BASELINE_INTERVAL)
    top, bottom, left, right = _region(CHARACTER_REGION, bounds.width, bounds.height)
    template = Template.from_image("character", frames[0].data[top:bottom, left:right])
    report["template_size"] = list(template.size)
    positions: list[tuple[int, int, float]] = []
    for index, frame in enumerate(frames):
        located = locate(frame, template)
        if located is None:
            raise ProbeError(
                EXIT_DETECTOR_UNRELIABLE, f"基线第 {index} 帧定位不到角色，检测方法不可靠"
            )
        positions.append(located)
    report["baseline_positions"] = [[p[0], p[1]] for p in positions]
    report["baseline_confidences"] = [round(p[2], 4) for p in positions]
    base_x = positions[0][0]
    drift = [p[0] - base_x for p in positions]
    report["baseline_drift_x"] = drift
    if max(abs(value) for value in drift) > BASELINE_MAX_DRIFT:
        raise ProbeError(
            EXIT_DETECTOR_UNRELIABLE, f"基线定位漂移过大：{drift}，检测方法不可靠"
        )
    selftest = detector_selftest(frames[-1], template, (top, bottom, left, right))
    report["detector_selftest"] = selftest
    if not all(bool(item["ok"]) for item in selftest):
        raise ProbeError(EXIT_DETECTOR_UNRELIABLE, "位移检测器合成自检未通过，不能用于真实判断")
    return frames, template


def estimate_shift(
    before: Frame,
    after: Frame,
    region: tuple[int, int, int, int],
    max_shift: int = 150,
) -> tuple[int, int, float]:
    """相位相关估计内容位移 (dx, dy)，dx > 0 表示内容右移。

    实测相位相关峰值索引与内容位移符号相反，因此取负。
    """
    top, bottom, left, right = region
    a = _to_gray(before.data[top:bottom, left:right])
    b = _to_gray(after.data[top:bottom, left:right])
    a = a - a.mean()
    b = b - b.mean()
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    spectrum = np.fft.rfft2(a * window) * np.conj(np.fft.rfft2(b * window))
    corr = np.fft.fftshift(np.fft.irfft2(spectrum, s=a.shape))
    cy, cx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dx = -(int(cx) - a.shape[1] // 2)
    dy = -(int(cy) - a.shape[0] // 2)
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return 0, 0, float(corr[cy, cx])
    return dx, dy, float(corr[cy, cx])


def _to_gray(array: np.ndarray) -> np.ndarray:
    """RGB -> 灰度 float64。"""
    return (
        0.299 * array[:, :, 0].astype(np.float64)
        + 0.587 * array[:, :, 1].astype(np.float64)
        + 0.114 * array[:, :, 2].astype(np.float64)
    )


def _judge(
    baseline: list[Frame],
    post: list[Frame],
    template: Template,
    info: WindowInfo,
    report: dict[str, object],
) -> bool:
    """比较输入前后的角色位置与背景位移，写结论到 report 并返回是否移动。"""
    positions: list[tuple[int, int, float]] = []
    for frame in post:
        located = locate(frame, template)
        if located is not None:
            positions.append(located)
    report["post_frames_captured"] = len(post)
    report["post_positions"] = [[p[0], p[1]] for p in positions]
    if not positions:
        raise ProbeError(EXIT_DETECTOR_UNRELIABLE, "输入后定位不到角色，无法判定")
    baseline_positions = report["baseline_positions"]
    assert isinstance(baseline_positions, list)
    base_x = int(baseline_positions[0][0])
    char_dx = positions[-1][0] - base_x
    region = _region(BACKGROUND_REGION, info.width, info.height)
    bg_dx, bg_dy, bg_peak = estimate_shift(baseline[-1], post[0], region)
    report["character_dx"] = char_dx
    report["background_shift_dx"] = bg_dx
    report["background_shift_dy"] = bg_dy
    report["background_shift_peak"] = round(bg_peak, 1)
    char_moved = abs(char_dx) >= MOVE_THRESHOLD_PX
    report["character_moved"] = char_moved
    moved = char_moved or abs(bg_dx) >= MOVE_THRESHOLD_PX
    if moved:
        report["verdict"] = (
            f"输入生效：角色屏幕 x 位移 {char_dx:+d} px，背景位移 {bg_dx:+d} px"
        )
    else:
        report["verdict"] = (
            f"注入成功但画面无变化（角色 dx={char_dx:+d}，背景 dx={bg_dx:+d}）：未移动，"
            "可能是游戏层输入过滤，或按键时长不足以产生可观测位移"
        )
    return moved


def write_png(path: Path, array: np.ndarray) -> None:
    """用标准库写 PNG（不引入图像库）。"""
    height, width, _ = array.shape
    raw = b"".join(b"\x00" + array[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def _save_evidence(out_dir: Path, baseline: list[Frame], post: list[Frame]) -> None:
    """把输入前最后一帧与输入后第一帧落盘，便于人工目视复核。"""
    np.save(out_dir / "before.npy", baseline[-1].data)
    np.save(out_dir / "after.npy", post[0].data)
    write_png(out_dir / "before.png", baseline[-1].data)
    write_png(out_dir / "after.png", post[0].data)


def _run_probe(report: dict[str, object], out_dir: Path) -> int:
    """执行完整探针流程；前置条件失败抛 ProbeError，成功返回退出码。

    关键约束：截图的窗口与按键的目标必须是**同一个 hwnd**。
    因此先由 WindowsCaptureProvider 绑定窗口并取出它的 hwnd，后续抢焦点、
    完整性判定、按键全部只用这个 hwnd；再在按键前复核 provider 绑定的窗口没变。
    """
    try:
        provider = WindowsCaptureProvider()
    except CaptureNotAvailableError as exc:
        raise ProbeError(EXIT_NO_WINDOW, f"找不到可截图的目标客户端窗口：{exc}") from exc
    with provider:
        hwnd = provider.hwnd
        if hwnd is None:
            raise ProbeError(EXIT_NO_WINDOW, "截图 Provider 未绑定到任何窗口")
        report["hwnd"] = hwnd
        report.update(check_precondition(hwnd))
        info = provider.window_info()
        report["window_title"] = info.title
        report["window_size"] = f"{info.width}x{info.height}"
        if not focus_window(hwnd):
            raise ProbeError(
                EXIT_NO_WINDOW, "目标窗口未能成为前台窗口，为避免误触其他软件，不按键"
            )
        report["focus_acquired"] = True
        if provider.hwnd != hwnd:
            raise ProbeError(
                EXIT_NO_WINDOW,
                f"截图窗口在抢焦点过程中发生变化（{hwnd} -> {provider.hwnd}），取消输入",
            )
        bounds = ScreenBounds(width=info.width, height=info.height)
        baseline, template = _collect_baseline(provider, report, bounds)
        plan = build_plan()
        report["plan_steps"] = len(plan)
        report["plan_bytes"] = plan_to_bytes(plan).decode("utf-8")
        execute_action(hwnd, bounds, plan, report)
        post = grab_frames(provider, POST_FRAMES, POST_INTERVAL)
        moved = _judge(baseline, post, template, info, report)
        _save_evidence(out_dir, baseline, post)
    report["status"] = "done"
    return EXIT_MOVED if moved else EXIT_NOT_MOVED


def _emit(report: dict[str, object]) -> None:
    """把结果以 JSON 打印到标准输出（便于人工与日志核对）。"""
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """解析命令行：只允许改证据输出目录，安全常量不接受外部覆盖。"""
    parser = argparse.ArgumentParser(
        description="独立输入探针：需在管理员 PowerShell 中手动执行（只按 1 次 right 键 0.45 秒）"
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / ".tmp" / "standalone_probe"),
        help="证据输出目录（默认 .tmp/standalone_probe）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """脚本入口：打印 JSON 报告并返回退出码。"""
    args = _parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        code = _run_probe(report, out_dir)
    except ProbeError as exc:
        report["status"] = "aborted"
        report["verdict"] = str(exc)
        report["evidence_dir"] = str(out_dir)
        _emit(report)
        return exc.exit_code
    report["evidence_dir"] = str(out_dir)
    _emit(report)
    return code


if __name__ == "__main__":
    sys.exit(main())
