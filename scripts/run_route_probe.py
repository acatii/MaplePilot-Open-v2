"""跑图探针：供**管理员** PowerShell 手动执行，在真实客户端里跑阶段 4 第二部分的主循环。

为什么必须管理员权限
    客户端 YOUR_CLIENT_TITLE 以 High 完整性级别运行，Windows UIPI 只允许向"同等或更低"
    完整性级别注入输入。普通权限进程的 SendInput 会被系统静默丢弃（既不报错也不
    返回失败）。这是项目硬约束 K2，因此本脚本启动第一步就自检完整性级别，
    未达 High 直接退出，一个键都不按。

用法
    # 第 1 步：采集角色模板（客户端里角色可见时执行一次）
    cd <仓库根目录>
    .venv/Scripts/python.exe scripts/run_route_probe.py --capture-template

    # 第 2 步：只定位与规划，不按键（先确认坐标换算正确）
    .venv/Scripts/python.exe scripts/run_route_probe.py --dry-run

    # 第 3 步：真正跑图（最多 5 次循环，每次按键 <= 0.2 秒）
    .venv/Scripts/python.exe scripts/run_route_probe.py

    默认参数即：--template .tmp/route_probe/character.png、
    --map data/legacy/王冠之地-新.json、--goal 118,60（该地图最右下平台点）。
    需要改目标时用 --goal x,y；坐标换算标定后加 --scale-x / --scale-y。

    # 按 Ctrl+C 可随时中断；中断后 finally 会 stop 后端并释放按键。

退出码
    0  到达目标（arrived=True）
    2  前置判定不满足（非管理员 / 目标完整性更高）
    3  找不到可截图窗口 / 抢焦点失败
    4  循环未到达（次数用尽 / 定位失败 / 输入被拒 / 寻路失败，详见 JSON 的 stop_reason）
    5  角色模板缺失或无法解码

安全边界
    - 循环次数 <= 5、单次按住 <= 0.2 秒：硬编码在 loop/runner.py，命令行只能调小。
    - 每次输入都经 SafetyValidator.enforce()，被拦截即停止。
    - 所有输入经 InputBackend（SoftwareInputBackend），finally 里无条件 stop()。
    - 本阶段不含打怪逻辑。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

# 允许直接以 python scripts/xxx.py 运行：把仓库根目录放进 sys.path。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior.input_humanizer import BehaviorProfile, InputHumanizer  # noqa: E402
from behavior.random_source import RandomSource  # noqa: E402
from capture.provider import CaptureNotAvailableError  # noqa: E402
from capture.windows import WindowsCaptureProvider  # noqa: E402
from core.config import load_config  # noqa: E402
from decision.strategy import make_strategy  # noqa: E402
from input.backend import InputBackend, ScreenBounds  # noqa: E402
from loop.route_runner import (  # noqa: E402
    CharacterLocator,
    LocateError,
    RouteRunner,
    RunnerLimits,
)
from loop.wiring import wire_runtime  # noqa: E402
from perception.template import Template, TemplateMatchError  # noqa: E402
from spatial.coordinate import Coordinate, CoordinateError  # noqa: E402
from spatial.graph import GraphError, build_graph  # noqa: E402
from spatial.map_view import MapViewport  # noqa: E402
from spatial.route import RouteError, load_route  # noqa: E402

# ---------- 退出码 ----------
EXIT_ARRIVED = 0
EXIT_PRECONDITION = 2
EXIT_NO_WINDOW = 3
EXIT_NOT_ARRIVED = 4
EXIT_TEMPLATE_MISSING = 5

# ---------- 安全常量（命令行只能调小） ----------
SEED = 20261106
DEFAULT_MAX_ITERATIONS = 5
DEFAULT_MAX_HOLD_SECONDS = 0.2
FOCUS_SETTLE = 0.35

#: 角色模板采集区域（比例表达，适配其他分辨率）。
#: 1280x720 上等于 y 395..500 / x 310..400 —— 取自 standalone_input_probe 的实测基线。
_BASE_WIDTH = 1280
_BASE_HEIGHT = 720
CHARACTER_REGION = (
    395 / _BASE_HEIGHT,
    500 / _BASE_HEIGHT,
    310 / _BASE_WIDTH,
    400 / _BASE_WIDTH,
)

# ---------- 完整性级别 ----------
INTEGRITY_LABELS: dict[str, str] = {
    "S-1-16-0": "Untrusted",
    "S-1-16-4096": "Low",
    "S-1-16-8192": "Medium",
    "S-1-16-12288": "High",
    "S-1-16-16384": "System",
    "S-1-16-20480": "Protected",
}
INTEGRITY_RANK: dict[str, int] = {
    "Untrusted": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "System": 4,
    "Protected": 5,
}
INJECTABLE_LEVELS: frozenset[str] = frozenset({"High", "System", "Protected"})
_TOKEN_INTEGRITY_LEVEL = 25
_TOKEN_QUERY = 0x0008
_PROCESS_QUERY_LIMITED = 0x1000
_SELF_PID = 0

#: PNG 魔数（用 bytes 构造，避免源码里出现转义序列）。
PNG_MAGIC = bytes([137, 80, 78, 71, 13, 10, 26, 10])
#: PNG 行首过滤字节（filter type 0 = None）。
PNG_FILTER_NONE = bytes([0])
#: 换行符（用 chr 构造，避免源码里出现转义序列）。
NEWLINE = chr(10)


class ProbeError(RuntimeError):
    """探针前置条件不满足或某一步失败；exit_code 决定进程退出码。"""

    def __init__(self, exit_code: int, message: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class _SidAndAttributes(ctypes.Structure):
    """SID_AND_ATTRIBUTES。"""

    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", ctypes.c_uint32)]


class _TokenMandatoryLabel(ctypes.Structure):
    """TOKEN_MANDATORY_LABEL，TokenIntegrityLevel 的返回结构。"""

    _fields_ = [("Label", _SidAndAttributes)]


def _integrity_from_token(advapi32: ctypes.WinDLL, token: ctypes.c_void_p) -> tuple[str, str]:
    """从令牌读出 (SID, 级别名)。"""
    size = ctypes.c_uint32()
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
        raise ProbeError(EXIT_PRECONDITION, f"读取完整性级别失败，错误码 {ctypes.get_last_error()}")
    label = ctypes.cast(buffer, ctypes.POINTER(_TokenMandatoryLabel)).contents
    raw = ctypes.c_wchar_p()
    if not advapi32.ConvertSidToStringSidW(label.Label.Sid, ctypes.byref(raw)):
        raise ProbeError(EXIT_PRECONDITION, "完整性 SID 转字符串失败")
    sid = str(raw.value)
    return sid, INTEGRITY_LABELS.get(sid, sid)


def read_integrity(pid: int = _SELF_PID) -> tuple[str, str]:
    """读取进程完整性级别，返回 (SID 字符串, 级别名)；pid=0 表示本进程。"""
    if sys.platform != "win32":
        raise ProbeError(EXIT_PRECONDITION, f"本脚本仅支持 Windows，当前平台 {sys.platform!r}")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    advapi32.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    advapi32.GetTokenInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]

    owned = pid != _SELF_PID
    handle = kernel32.GetCurrentProcess() if pid == _SELF_PID else None
    if handle is None:
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED, 0, pid)
    if not handle:
        raise ProbeError(
            EXIT_PRECONDITION, f"OpenProcess 失败：pid={pid}，错误码 {ctypes.get_last_error()}"
        )
    token = ctypes.c_void_p()
    try:
        if not advapi32.OpenProcessToken(handle, _TOKEN_QUERY, ctypes.byref(token)):
            raise ProbeError(
                EXIT_PRECONDITION,
                f"OpenProcessToken 失败：pid={pid}，错误码 {ctypes.get_last_error()}",
            )
        return _integrity_from_token(advapi32, token)
    finally:
        if token:
            kernel32.CloseHandle(token)
        if owned:
            kernel32.CloseHandle(handle)


def _window_pid(hwnd: int) -> int:
    """取窗口所属进程 id。"""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    pid = ctypes.c_uint32()
    user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
    return int(pid.value)


def check_precondition(hwnd: int) -> dict[str, object]:
    """完整性前置判定：本进程必须达到可注入级别，且不低于目标窗口。"""
    sid, level = read_integrity(_SELF_PID)
    facts: dict[str, object] = {"agent_integrity_sid": sid, "agent_integrity": level}
    if level not in INJECTABLE_LEVELS:
        raise ProbeError(
            EXIT_PRECONDITION,
            f"前置判定失败：本进程完整性为 {level}（{sid}），未达到 High。"
            "请用「以管理员身份运行」的 PowerShell 启动本脚本；本次未按任何键。",
        )
    target_sid, target_level = read_integrity(_window_pid(hwnd))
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
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    return int(user32.GetForegroundWindow() or 0) == int(hwnd)


def focus_window(hwnd: int) -> bool:
    """把目标窗口置前，并返回它当前是否真的是前台窗口。"""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.ShowWindow(ctypes.c_void_p(hwnd), 9)  # SW_RESTORE
    user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
    time.sleep(FOCUS_SETTLE)
    return is_foreground(hwnd)


def write_png(path: Path, array: np.ndarray) -> None:
    """用标准库写 PNG（不引入图像库）。"""
    height, width, _ = array.shape
    raw = b"".join(PNG_FILTER_NONE + array[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = PNG_MAGIC
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def _region(width: int, height: int) -> tuple[int, int, int, int]:
    """把 CHARACTER_REGION 比例换算成像素区域 (top, bottom, left, right)。"""
    y0, y1, x0, x1 = CHARACTER_REGION
    top = max(0, min(height - 1, int(round(y0 * height))))
    bottom = max(top + 1, min(height, int(round(y1 * height))))
    left = max(0, min(width - 1, int(round(x0 * width))))
    right = max(left + 1, min(width, int(round(x1 * width))))
    return top, bottom, left, right


def _open_provider() -> WindowsCaptureProvider:
    """绑定真实客户端窗口。"""
    try:
        return WindowsCaptureProvider()
    except CaptureNotAvailableError as exc:
        raise ProbeError(EXIT_NO_WINDOW, f"找不到可截图的目标客户端窗口：{exc}") from exc


def capture_template(out_dir: Path) -> int:
    """采集角色模板：截一帧，按比例裁出角色区域并落盘为 PNG。"""
    provider = _open_provider()
    with provider:
        info = provider.window_info()
        frame = provider.grab()
    top, bottom, left, right = _region(info.width, info.height)
    crop = frame.data[top:bottom, left:right]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "character.png"
    write_png(path, np.ascontiguousarray(crop))
    write_png(out_dir / "full_frame.png", np.ascontiguousarray(frame.data))
    print(
        json.dumps(
            {
                "status": "template_captured",
                "template_path": str(path),
                "full_frame_path": str(out_dir / "full_frame.png"),
                "window_title": info.title,
                "window_size": f"{info.width}x{info.height}",
                "crop_region": [top, bottom, left, right],
                "crop_size": f"{right - left}x{bottom - top}",
                "note": "请目视确认 character.png 里只有角色本体；若裁偏了，"
                "修改脚本 CHARACTER_REGION 比例后重新采集。",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def load_character_template(path: Path) -> Template:
    """加载角色模板；文件缺失或无法解码时明确报错（不猜）。"""
    if not path.is_file():
        raise ProbeError(
            EXIT_TEMPLATE_MISSING,
            f"角色模板不存在：{path}。请先运行 --capture-template 采集模板"
            "（data/legacy/ 里只有怪物模板，没有角色模板）。",
        )
    try:
        return Template.from_file(path, name="character")
    except TemplateMatchError as exc:
        raise ProbeError(EXIT_TEMPLATE_MISSING, f"角色模板无法解码：{path}：{exc}") from exc


def _parse_goal(text: str) -> Coordinate:
    """解析 --goal 为 map 坐标。"""
    parts = [item.strip() for item in text.replace("，", ",").split(",")]
    if len(parts) != 2:
        raise ProbeError(EXIT_PRECONDITION, f"--goal 必须是 x,y 形式，实际：{text!r}")
    try:
        x, y = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ProbeError(EXIT_PRECONDITION, f"--goal 坐标必须是整数，实际：{text!r}") from exc
    try:
        return Coordinate.map_point(x, y)
    except CoordinateError as exc:
        raise ProbeError(EXIT_PRECONDITION, f"--goal 坐标非法：{exc}") from exc


def _build_humanizer(hold: float) -> InputHumanizer:
    """构造关闭随机波动的拟人化器（按住时长由 runner 夹紧到硬上限）。"""
    profile = BehaviorProfile(
        name="route-probe",
        key_hold_base=hold,
        key_hold_sigma=0.0,
        key_interval_base=0.0,
        key_interval_sigma=0.0,
        reaction_median=0.15,
        reaction_sigma=0.0,
        micro_pause_probability=0.0,
    )
    return InputHumanizer(profile=profile, random_source=RandomSource(SEED))


def _run_loop(args: argparse.Namespace, report: dict[str, object], out_dir: Path) -> int:
    """执行跑图主循环，返回退出码。"""
    route_path = Path(args.map)
    if not route_path.is_file():
        raise ProbeError(EXIT_PRECONDITION, f"地图路线文件不存在：{route_path}")
    try:
        route = load_route(route_path)
        graph = build_graph(route)
    except (RouteError, GraphError) as exc:
        raise ProbeError(EXIT_PRECONDITION, f"路线加载或建图失败：{exc}") from exc
    report["map_name"] = route.map_name
    report["map_steps"] = route.step_count
    report["graph"] = str(graph)
    report["graph_bounds"] = list(route.bounds())

    template = load_character_template(Path(args.template))
    report["template_path"] = str(Path(args.template))
    report["template_size"] = list(template.size)

    viewport = MapViewport.static(scale_x=args.scale_x, scale_y=args.scale_y)
    report["viewport"] = str(viewport)
    if viewport.is_identity_scale:
        report["scale_warning"] = (
            "scale 未标定（默认 1:1）。地图单位与视口像素的真实比例尚未实测，"
            "若 --dry-run 打印的 map 坐标明显偏离路线，请用 --scale-x/--scale-y 显式指定。"
        )

    provider = _open_provider()
    with provider:
        info = provider.window_info()
        hwnd = provider.hwnd
        if hwnd is None:
            raise ProbeError(EXIT_NO_WINDOW, "截图 Provider 未绑定到任何窗口")
        report["hwnd"] = hwnd
        report["window_title"] = info.title
        report["window_size"] = f"{info.width}x{info.height}"
        report.update(check_precondition(hwnd))
        if not focus_window(hwnd):
            raise ProbeError(
                EXIT_NO_WINDOW, "目标窗口未能成为前台窗口，为避免误触其他软件，不按键"
            )
        report["focus_acquired"] = True

        locator = CharacterLocator(
            template, viewport=viewport, min_confidence=args.min_confidence
        )
        goal = _parse_goal(args.goal)

        if args.dry_run:
            return _dry_run(provider, locator, graph, goal, report, out_dir)

        # 装配统一走 loop.wiring（AGENTS.md 3.4：不留手写装配的后门）。
        # bounds 用真实客户区尺寸——它不该写进配置文件（换分辨率就失效）。
        bounds = ScreenBounds(width=info.width, height=info.height)
        wiring = wire_runtime(load_config(), bounds=bounds)
        backend: InputBackend = wiring.backend
        validator = wiring.validator
        runner = RouteRunner(
            capture=provider,
            locator=locator,
            backend=backend,
            validator=validator,
            strategy=make_strategy(),
            humanizer=_build_humanizer(args.hold_seconds),
            limits=RunnerLimits(
                max_iterations=args.max_iterations, max_key_hold_seconds=args.hold_seconds
            ),
        )
        report["limits"] = {
            "max_iterations": runner.limits.max_iterations,
            "max_key_hold_seconds": runner.limits.max_key_hold_seconds,
        }
        try:
            result = runner.run(goal, graph=graph)
        except KeyboardInterrupt as exc:
            validator.engage_kill_switch("用户 Ctrl+C 中断")
            report["interrupted"] = True
            raise ProbeError(
                EXIT_NOT_ARRIVED, "用户中断（Ctrl+C），已触发 kill switch"
            ) from exc
        finally:
            backend.stop()
            report["backend_stopped"] = backend.stopped

    report["arrived"] = result.arrived
    report["stop_reason"] = result.stop_reason
    report["iterations"] = result.iterations
    report["trace"] = [str(record) for record in result.trace]
    report["plan_nodes"] = 0 if result.plan is None else len(result.plan.nodes)
    report["plan_distance"] = 0.0 if result.plan is None else result.plan.distance
    _save_trace(out_dir, result.trace)
    return EXIT_ARRIVED if result.arrived else EXIT_NOT_ARRIVED


def _dry_run(
    provider: WindowsCaptureProvider,
    locator: CharacterLocator,
    graph,
    goal: Coordinate,
    report: dict[str, object],
    out_dir: Path,
) -> int:
    """只定位 + 规划，不按任何键（首次真实运行前必须先跑这一步）。"""
    frame = provider.grab()
    try:
        located = locator.locate(frame)
    except LocateError as exc:
        raise ProbeError(EXIT_NOT_ARRIVED, f"定位失败：{exc}") from exc
    report["located_viewport"] = str(located.viewport)
    report["located_map"] = str(located.map_point)
    report["located_confidence"] = round(located.confidence, 4)
    report["located_source"] = located.source
    try:
        plan = graph.find_path(located.map_point, goal)
    except GraphError as exc:
        raise ProbeError(EXIT_NOT_ARRIVED, f"寻路失败：{exc}") from exc
    report["plan_nodes"] = len(plan.nodes)
    report["plan_distance"] = plan.distance
    report["plan_snapped_start"] = str(plan.snapped_start)
    report["plan_snapped_goal"] = str(plan.snapped_goal)
    report["plan_next_waypoints"] = [str(point) for point in plan.waypoints[:6]]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_png(out_dir / "dry_run_frame.png", np.ascontiguousarray(frame.data))
    report["dry_run_frame"] = str(out_dir / "dry_run_frame.png")
    return EXIT_ARRIVED


def _save_trace(out_dir: Path, trace: tuple) -> None:
    """把每次循环的记录落盘为 JSONL，便于事后核对决策理由。"""
    if not trace:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "trace.jsonl"
    lines = [
        json.dumps(
            {
                "index": record.index,
                "map": str(record.located.map_point),
                "viewport": str(record.located.viewport),
                "confidence": round(record.located.confidence, 4),
                "source": record.located.source,
                "key": record.key,
                "reason": record.reason,
                "distance": record.distance,
                "hold_seconds": record.hold_seconds,
                "next_waypoint": (
                    None if record.next_waypoint is None else str(record.next_waypoint)
                ),
            },
            ensure_ascii=False,
        )
        for record in trace
    ]
    path.write_text(NEWLINE.join(lines) + NEWLINE, encoding="utf-8")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """解析命令行；安全上限只能调小。"""
    parser = argparse.ArgumentParser(
        description="跑图探针：需在管理员 PowerShell 中手动执行（不含打怪逻辑）"
    )
    parser.add_argument("--capture-template", action="store_true", help="只采集角色模板后退出")
    parser.add_argument(
        "--template", default=str(ROOT / ".tmp" / "route_probe" / "character.png")
    )
    parser.add_argument("--map", default=str(ROOT / "data" / "legacy" / "王冠之地-新.json"))
    parser.add_argument("--goal", default="118,60", help="目标 map 坐标，x,y 形式")
    parser.add_argument("--out", default=str(ROOT / ".tmp" / "route_probe"))
    parser.add_argument("--dry-run", action="store_true", help="只定位与规划，不按键")
    parser.add_argument(
        "--scale-x", type=int, default=1, help="1 个地图单位 = 几个视口像素"
    )
    parser.add_argument(
        "--scale-y", type=int, default=1, help="1 个地图单位 = 几个视口像素"
    )
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument(
        "--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS, help="最多 5"
    )
    parser.add_argument(
        "--hold-seconds", type=float, default=DEFAULT_MAX_HOLD_SECONDS, help="最多 0.2"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """脚本入口：打印 JSON 报告并返回退出码。"""
    args = _parse_args(argv)
    out_dir = Path(args.out)
    report: dict[str, object] = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        if args.capture_template:
            return capture_template(out_dir)
        code = _run_loop(args, report, out_dir)
    except ProbeError as exc:
        report["status"] = "aborted"
        report["verdict"] = str(exc)
        report["evidence_dir"] = str(out_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return exc.exit_code
    report["status"] = "done"
    report["evidence_dir"] = str(out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
