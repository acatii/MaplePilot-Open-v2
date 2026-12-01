"""真实客户端闭环探针：视觉定位 + 反馈驱动执行（阶段 4 第三部分）。

与 scripts/run_route_probe.py 的区别
----------------------------------
run_route_probe.py 跑的是**旧的开环查表**实现（loop/route_runner.py，靠角色模板
定位 + 查表按住时长）。本脚本跑的是**新的闭环**实现（loop/runner.py）：
每一轮都重新截图、重新定位、重新决策，按键后一定验证角色到底动没动。

为什么必须管理员权限
--------------------
客户端 YOUR_CLIENT_TITLE 以 High 完整性级别运行，Windows UIPI 只允许向"同等或更低"
完整性级别注入输入。普通权限进程的 SendInput 会被系统静默丢弃（既不报错也不
返回失败）。这是项目硬约束 K2，因此本脚本启动第一步就自检完整性级别，
未达 High 直接退出，一个键都不按。

用法
----
    # 第 0 步：先确认标定参数（离线，不碰游戏）
    .venv/Scripts/python.exe scripts/calibrate_minimap.py

    # 第 1 步：只截图 + 定位 + 换算，不按键（强烈建议先跑这个）
    .venv/Scripts/python.exe scripts/run_closed_loop_probe.py --dry-run

    # 第 2 步：真正跑闭环（最多 5 次循环，每次按键 <= 0.2 秒）
    .venv/Scripts/python.exe scripts/run_closed_loop_probe.py \
        --goal 500,-300 --scale-x 9.4 --scale-y 5.53 \
        --origin-x -940 --origin-y 240

    # 没有实测标定时，可以用地图 bounds 的数学估算先跑通链路：
    .venv/Scripts/python.exe scripts/run_closed_loop_probe.py --goal 500,-300 --estimate

    # 定位失败时想看"候选框都被谁否决了"（截图与框图存到 .tmp/locator_debug/）：
    .venv/Scripts/python.exe scripts/run_closed_loop_probe.py \
        --goal 500,-300 --dry-run --debug-locator

    # 按 Ctrl+C 可随时中断；中断后 finally 会 stop 后端并释放按键。

    # 若完整性级别读数异常（终端确已是管理员却被拒），可强行跳过检查：
    .venv/Scripts/python.exe scripts/run_closed_loop_probe.py \
        --goal 500,-300 --origin-x -940 --origin-y 240 \
        --scale-x 3.629 --scale-y 2.135 --force-unsafe-execution

    # 强制跳过后若客户端确实是 High 而本进程更低，输入会被 UIPI 静默丢弃
    # （按键无反应也不报错），所以只在确认环境无误时使用。

退出码
------
    0  到达目标（arrived=True）
    1  参数错误
    2  前置判定不满足（非管理员；可加 --force-unsafe-execution 跳过）
    3  找不到可截图窗口
    4  闭环未到达（次数用尽 / 定位失败 / 输入被拒 / 卡住，详见 stop_reason）
    5  未标定且没有 --estimate（拒绝猜测坐标）

完整性级别自检
--------------
启动第一步读取当前进程的 TokenIntegrityLevel（信息类 **25**，不是 18），
无论通过与否都打印实测读数：级别名 + RID + SID。读取失败时一并打印 Win32
错误码——历史 bug 就是"静默返回 None"导致管理员被误判且无从排查。

安全边界（全部硬编码在 loop/runner.py，命令行只能调小）
------------------------------------------------------
    - 循环次数 <= 5（MAX_ITERATIONS）；
    - 单次按住 <= 0.2 秒（MAX_KEY_HOLD_SECONDS）；
    - 每次输入都经 SafetyValidator.enforce()，被拦截即停止；
    - 所有输入经 InputBackend，finally 里无条件 stop()；
    - 低置信度绝不触发输入（硬约束 5）；
    - 本阶段不含打怪逻辑。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Final

# 允许直接以 python scripts/xxx.py 运行：把仓库根目录放进 sys.path。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavior.input_humanizer import InputHumanizer  # noqa: E402
from behavior.random_source import RandomSource  # noqa: E402
from capture.provider import CaptureNotAvailableError  # noqa: E402
from capture.windows import WindowsCaptureProvider  # noqa: E402
from core.config import load_config  # noqa: E402
from decision.strategy import make_strategy  # noqa: E402
from input.backend import InputBackend  # noqa: E402
from input.foreground import abort_message, prepare_capture  # noqa: E402
from input.integrity import (  # noqa: E402
    HIGH_INTEGRITY_RID,
    format_integrity,
    read_integrity,
)
from loop.layered_locator import (  # noqa: E402
    LayeredSelfLocator,
    LayeredSelfLocatorAdapter,
)
from loop.position_tracker import PositionTrackerConfig  # noqa: E402
from loop.runner import (  # noqa: E402
    DEFAULT_ARRIVAL_TOLERANCE,
    MAX_ITERATIONS,
    MAX_KEY_HOLD_SECONDS,
    STOP_NOT_CALIBRATED,
    ClosedLoopRunner,
    LoopLimits,
    LoopLocateError,
)
from loop.wiring import (  # noqa: E402
    build_motion_config,
    wire_runtime,
)
from perception.self_locator import (  # noqa: E402
    LocatorDiagnosis,
    MinimapFrameNotFound,
    SelfLocator,
    SelfLocatorError,
)
from spatial.coordinate import Coordinate  # noqa: E402
from spatial.graph import GraphError, build_graph  # noqa: E402
from spatial.minimap_map import (  # noqa: E402
    AffineMinimapMapper,
    MinimapCalibration,
    NotCalibratedError,
    UncalibratedMinimapMapper,
    default_calibration,
    measured_calibration_table,
)
from spatial.path_latch import PathLatch  # noqa: E402
from spatial.route import RouteError, load_route  # noqa: E402

#: 退出码。
EXIT_ARRIVED: Final[int] = 0
EXIT_BAD_ARGS: Final[int] = 1
EXIT_NOT_ADMIN: Final[int] = 2
EXIT_NO_WINDOW: Final[int] = 3
EXIT_NOT_ARRIVED: Final[int] = 4
EXIT_NOT_CALIBRATED: Final[int] = 5
#: 前台校验失败：游戏不在前台，拒绝按键。
EXIT_NOT_FOREGROUND: Final[int] = 6

#: 需要管理员（High 完整性级别）才能注入输入。
#: 保留该常量供外部引用；判定逻辑已收敛到 input/integrity.py。
HIGH_INTEGRITY_LEVEL: Final[int] = HIGH_INTEGRITY_RID

#: --debug-locator 的默认输出目录（.tmp/ 已 gitignore，不会污染版本库）。
DEFAULT_DEBUG_DIR: Final[Path] = Path(".tmp") / "locator_debug"


def current_integrity_level() -> int | None:
    """读取当前进程的完整性级别 RID（失败返回 None）。

    历史 bug：这里曾用信息类 18（TokenElevationType，返回 DWORD 枚举而非
    SID 指针），且未声明 ctypes 签名导致伪句柄 -1 被截断成 32 位，
    OpenProcessToken 报 ERROR_INVALID_HANDLE(6)。两个 bug 叠加使管理员
    也被判成"非管理员"。实现已收敛到 input/integrity.py，此处只做转发。
    """
    return read_integrity().rid


def is_elevated() -> bool:
    """是否达到可向 High 客户端注入输入的完整性级别。"""
    return read_integrity().injectable


def parse_goal(text: str) -> Coordinate:
    """解析 --goal x,y（允许中文逗号）。"""
    parts = text.replace("，", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"目标必须是 x,y 两个整数，实际：{text!r}")
    try:
        x, y = (int(p.strip()) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"目标坐标不是整数：{text!r}") from exc
    return Coordinate.map_point(x, y)


def load_debug_renderer():
    """按文件路径加载 scripts/locator_debug.py（scripts/ 不是包，无法常规 import）。"""
    import importlib.util

    path = Path(__file__).resolve().parent / "locator_debug.py"
    if not path.is_file():
        raise SystemExit(f"调试图渲染模块缺失：{path}")
    spec = importlib.util.spec_from_file_location("locator_debug", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载调试图渲染模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report_diagnosis(
    diagnosis: LocatorDiagnosis,
    frame_data,
    debug_dir: Path,
    *,
    enable_debug: bool,
) -> None:
    """把诊断结果打印到终端；启用 --debug-locator 时额外落盘调试图。

    这个函数只负责"报告"，绝不改变定位结果——定位失败就是失败。
    """
    renderer = load_debug_renderer()
    print("", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print("定位器诊断报告", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print(renderer.format_diagnosis_report(diagnosis), file=sys.stderr)
    if not enable_debug:
        print("", file=sys.stderr)
        print("提示：加 --debug-locator 可把原始截图与候选框图保存下来。", file=sys.stderr)
        return
    try:
        artifacts = renderer.save_debug_artifacts(debug_dir, frame_data, diagnosis)
    except OSError as exc:
        print(f"调试图保存失败：{exc}", file=sys.stderr)
        return
    print("", file=sys.stderr)
    print("调试图已保存：", file=sys.stderr)
    for kind, path in artifacts.items():
        print(f"  {kind:<11}: {path.resolve()}", file=sys.stderr)


def parse_content_size(text: str) -> tuple[int, int]:
    """解析 "124x85" 形式的小地图内容区尺寸。"""
    try:
        width_text, height_text = text.lower().split("x")
        width, height = int(width_text), int(height_text)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(
            f"content-size 必须是 WxH（如 124x85）：{text!r}"
        ) from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"content-size 必须为正整数：{text!r}")
    return width, height


def parse_minimap_box(text: str | None) -> tuple[int, int, int, int] | None:
    """解析 --minimap-box 的 x,y,w,h。

    为什么要单独解析而不是直接在 argparse 里转：
    出错时必须给出**看得懂的提示**（告诉用户格式长什么样），
    而不是 argparse 默认的 "invalid value"。真机测试每次都要开游戏配合，
    一次格式错误不该浪费一轮往返。
    """
    if text is None:
        return None
    parts = [p.strip() for p in text.replace("，", ",").split(",")]
    if len(parts) != 4:
        raise SystemExit(
            f"--minimap-box 需要 4 个数字 x,y,w,h，实际给的是：{text!r}\n"
            "例如：--minimap-box 12,62,134,87"
        )
    try:
        left, top, width, height = (int(p) for p in parts)
    except ValueError:
        raise SystemExit(
            f"--minimap-box 必须是整数，实际给的是：{text!r}\n"
            "例如：--minimap-box 12,62,134,87"
        ) from None
    return (left, top, width, height)


def _build_tracker_config(args: argparse.Namespace) -> PositionTrackerConfig | None:
    """按 CLI 参数构造物理积分跟踪器配置（仅 --use-physical-model 生效）。"""
    if not getattr(args, "use_physical_model", False):
        return None
    step = getattr(args, "measurement_step_px", None)
    if step is None:
        return PositionTrackerConfig()
    return PositionTrackerConfig(measurement_step_px=float(step))


def build_mapper(args: argparse.Namespace) -> tuple[object, str]:
    """按命令行参数构造坐标换算器，返回 (mapper, 说明)。"""
    if args.use_calibration_table:
        table = measured_calibration_table()
        width, height = args.content_size
        mapper = AffineMinimapMapper(
            table, map_id=args.map_id, content_size=(width, height)
        )
        return mapper, f"实测标定表（{args.map_id} {width}x{height}）"
    if args.estimate:
        calibration = default_calibration()
        return (
            AffineMinimapMapper(calibration),
            f"数学估算（地图 bounds + {args.side:g}px 小地图，未经实测校验）",
        )
    provided = [args.origin_x, args.origin_y, args.scale_x, args.scale_y]
    if any(v is not None for v in provided):
        if any(v is None for v in provided):
            raise SystemExit(
                "标定参数必须同时给出 --origin-x --origin-y --scale-x --scale-y；"
                "或改用 --estimate 先跑通链路"
            )
        calibration = MinimapCalibration(
            origin_x=float(args.origin_x),
            origin_y=float(args.origin_y),
            scale_x=float(args.scale_x),
            scale_y=float(args.scale_y),
            flip_y=bool(args.flip_y),
        )
        return AffineMinimapMapper(calibration), "命令行实测标定"
    if args.allow_uncalibrated:
        return (
            UncalibratedMinimapMapper(),
            "未标定（已加 --allow-uncalibrated：将用小地图像素当坐标）",
        )
    return UncalibratedMinimapMapper(), "未标定（将拒绝执行闭环）"


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="真实客户端闭环探针（视觉定位 + 反馈执行）")
    parser.add_argument("--goal", type=parse_goal, required=True, help="目标 map 坐标 x,y")
    parser.add_argument(
        "--sustain",
        action="store_true",
        help=(
            "启用方案 B：持续按住 + 预测刹车（顺滑移动）。"
            "默认关闭，走旧的定长脉冲路径。"
        ),
    )
    parser.add_argument(
        "--use-physical-model",
        action="store_true",
        help=(
            "决策 1：测速改用 PositionTracker（物理积分 + 稀疏量化校正），"
            "替代默认的差分 + EMA。默认关闭，保持与历史行为一致，便于 A/B 对比。"
        ),
    )
    parser.add_argument(
        "--measurement-step-px",
        type=float,
        default=None,
        help=(
            "量化步长（world px per minimap px），仅 --use-physical-model 生效。"
            "留空用实测默认值 15.85。"
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="只定位与换算，绝不按键")
    parser.add_argument(
        "--frames",
        type=int,
        default=1,
        help="dry-run 连续采样的帧数（默认 1；感知冒烟建议 10）",
    )
    parser.add_argument(
        "--use-calibration-table",
        action="store_true",
        help="从实测标定表读取参数（measured_calibration_table，记录缺失会报错）",
    )
    parser.add_argument(
        "--map-id",
        default="神秘岛 - 王冠之地",
        help="标定表 map_id（默认 神秘岛 - 王冠之地）",
    )
    parser.add_argument(
        "--content-size",
        type=parse_content_size,
        default=(124, 85),
        help="小地图内容区尺寸 WxH（默认 124x85）",
    )
    parser.add_argument("--estimate", action="store_true", help="用地图 bounds 的数学估算标定")
    parser.add_argument("--side", type=float, default=200.0, help="小地图边长像素（默认 200）")
    parser.add_argument("--origin-x", type=float, default=None, help="标定 origin_x")
    parser.add_argument("--origin-y", type=float, default=None, help="标定 origin_y")
    parser.add_argument("--scale-x", type=float, default=None, help="标定 scale_x")
    parser.add_argument("--scale-y", type=float, default=None, help="标定 scale_y")
    parser.add_argument(
        "--flip-y",
        action="store_true",
        default=False,
        help="标定 flip_y（默认 False：实测小地图 y 与世界 y 同向，均向下为正）",
    )
    parser.add_argument(
        "--tolerance", type=int, default=DEFAULT_ARRIVAL_TOLERANCE,
        help=f"到达容差（world 单位，默认 {DEFAULT_ARRIVAL_TOLERANCE}）",
    )
    parser.add_argument(
        "--iterations", type=int, default=MAX_ITERATIONS,
        help=f"最大循环次数（默认且上限 {MAX_ITERATIONS}）",
    )
    parser.add_argument("--title", default=None, help="目标窗口标题前缀（默认内置候选）")
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="跳过回车确认与倒计时（无人值守时用；仍会校验前台窗口）",
    )
    parser.add_argument(
        "--route",
        default=None,
        help="地图路线 JSON 路径；不给则用【终点即唯一路点】的直线测试模式",
    )
    parser.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="未标定时允许用小地图像素当坐标（够验证防打转，不需地图文件）",
    )
    parser.add_argument(
        "--minimap-box",
        default=None,
        help="手动指定小地图窗口 x,y,w,h（跳过自动白框检测；用 tools/minimap_box.py 量）",
    )
    parser.add_argument(
        "--debug-locator",
        action="store_true",
        help=f"定位失败时把原始截图/候选框图/诊断报告存到 {DEFAULT_DEBUG_DIR}",
    )
    parser.add_argument(
        "--debug-dir",
        default=str(DEFAULT_DEBUG_DIR),
        help=f"调试图输出目录（默认 {DEFAULT_DEBUG_DIR}）",
    )
    parser.add_argument(
        "--force-unsafe-execution",
        action="store_true",
        help="跳过完整性级别检查强行执行（仅当你确认终端已是管理员、只是读数异常时用）",
    )
    args = parser.parse_args(argv)

    # 1) 前置判定：非管理员一律不按键（UIPI 会静默丢弃输入）。
    #    无论通过与否都打印实测读数，避免"不知道为什么被拒"。
    if not args.dry_run:
        info = read_integrity()
        print(format_integrity(info))
        if not info.injectable:
            if not args.force_unsafe_execution:
                print(
                    "拒绝执行：当前进程未达 High 完整性级别，客户端会静默丢弃输入。",
                    file=sys.stderr,
                )
                if not info.available:
                    print(
                        "（完整性级别读取失败，上面已给出底层原因。）",
                        file=sys.stderr,
                    )
                print("请以管理员身份重新运行。", file=sys.stderr)
                print(
                    "若确认环境无误、只是本机读数异常，可加 --force-unsafe-execution 跳过。",
                    file=sys.stderr,
                )
                return EXIT_NOT_ADMIN
            print(
                "警告：已用 --force-unsafe-execution 跳过完整性检查。",
                file=sys.stderr,
            )
            print(
                "      若客户端确为 High 而本进程更低，输入会被 UIPI 静默丢弃"
                "（按键无反应、无报错）。",
                file=sys.stderr,
            )

    # 2) 标定参数。
    try:
        mapper, calibration_note = build_mapper(args)
    except NotCalibratedError as exc:
        print(f"标定表读取失败：{exc}", file=sys.stderr)
        return EXIT_NOT_CALIBRATED
    print(f"标定：{calibration_note}")
    print(f"目标：{args.goal}")

    # 未标定时的降级。
    #
    # 背景：老板可能在任何地图上，手上没有地图 JSON，也就无法反解标定。
    # 但"验证防打转"其实**不需要**世界坐标——只需要一个能比较远近的坐标。
    #
    # 所以未标定时不再直接拒绝，而是退化为**小地图像素坐标**
    # （scale=1、origin=0，即直接把小地图像素当坐标用）。
    # 这足够验证"是否单调推进、是否回头"，因为：
    #   - 方向判断只需要相对大小；
    #   - 距离比较只需要同一坐标系内的比例。
    # 唯一的代价：日志里的坐标是小地图像素，不是游戏世界坐标。
    if not mapper.calibrated:
        if not args.allow_uncalibrated:
            print("未标定：拒绝执行闭环（不猜坐标）。", file=sys.stderr)
            print("三种解决办法：", file=sys.stderr)
            print(
                "  1) 加 --allow-uncalibrated：用小地图像素当坐标（够验防打转）",
                file=sys.stderr,
            )
            print("  2) 加 --estimate：用数学估算（坐标近似，仅供冒烟）", file=sys.stderr)
            print("  3) 跑 scripts/calibrate_minimap.py 做实测标定（最准）", file=sys.stderr)
            return EXIT_NOT_CALIBRATED
        mapper = AffineMinimapMapper(
            MinimapCalibration(scale_x=1.0, scale_y=1.0, flip_y=False)
        )
        print(
            "⚠️  未标定，已切换到【像素坐标模式】："
            "坐标单位是小地图像素，不是游戏世界坐标。"
        )
        print("    这只影响坐标数值，不影响【是否打转】的判断。")

    # 3) 截图窗口。
    try:
        capture = WindowsCaptureProvider(args.title)
    except CaptureNotAvailableError as exc:
        print(f"找不到可截图窗口：{exc}", file=sys.stderr)
        return EXIT_NO_WINDOW

    backend: InputBackend | None = None
    try:
        # 生产链路：分层定位器（第一层白框 -> 第二层质心）适配成统一 LocatorLike。
        # 旧 SelfLocator 仅保留为失败诊断器（diagnose_minimap），不参与定位。
        manual_window = parse_minimap_box(args.minimap_box)
        if manual_window is not None:
            print(f"小地图：手动指定窗口 {manual_window}（跳过自动白框检测）")
        locator = LayeredSelfLocatorAdapter(
            LayeredSelfLocator(
                mapper=mapper,
                fallback_to_structure=False,
                manual_window=manual_window,
            ),
            diagnostic_locator=SelfLocator(),
        )
        limits = LoopLimits(
            max_iterations=min(max(1, args.iterations), MAX_ITERATIONS),
            max_key_hold_seconds=MAX_KEY_HOLD_SECONDS,
            arrival_tolerance=args.tolerance,
        )

        # **截图/按键前必须确认游戏在前台**。
        #
        # 这一步必须在 dry-run 分支**之前**。第一版把它放在 dry-run 之后，
        # 导致 --dry-run 完全跳过了前台确认：游戏还在后台就截图，
        # 截到的是 PowerShell 黑屏，于是报 "找不到小地图白框"——
        # 看起来像识别算法的问题，实际是截图截错了窗口。
        #
        # 教训：dry-run 虽然"不按键"，但它**仍然要截图**，
        # 所以前台确认一步都不能省。
        window = capture.window_info()
        ok, fg_detail = prepare_capture(
            window.hwnd, args.title or "", seconds=5, skip=args.no_wait
        )
        if not ok:
            print(abort_message(fg_detail), file=sys.stderr)
            print(file=sys.stderr)
            print(
                "截图必须在游戏窗口处于前台时进行，否则截到的是别的窗口。",
                file=sys.stderr,
            )
            return EXIT_NOT_FOREGROUND

        if args.dry_run:
            # dry-run：连续采样 frames 帧，只定位与换算，绝不按键。
            # 每帧打印一行 JSON（供感知冒烟脚本落盘），第一帧额外打印人读摘要。
            frames = max(1, int(args.frames))
            failures = 0
            first: dict[str, object] | None = None
            for index in range(frames):
                frame = capture.grab()
                row: dict[str, object] = {"frame": index, "chain": str(locator)}
                try:
                    position = locator.locate(frame)
                except (MinimapFrameNotFound, LoopLocateError, SelfLocatorError) as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    failures += 1
                else:
                    row.update({
                        "minimap": str(position.minimap),
                        "px": round(position.minimap_x, 2),
                        "py": round(position.minimap_y, 2),
                        "confidence": round(position.confidence, 4),
                        "source": position.source,
                        "area": position.dot_area,
                    })
                    if mapper.calibrated:
                        row["world"] = str(mapper.to_world(*position.as_map_input()))
                    else:
                        row["world"] = "NotCalibratedError(未标定，拒绝换算)"
                    if first is None:
                        first = row
                print(json.dumps(row, ensure_ascii=False))
            if first is not None:
                print(f"小地图 ROI：{first['minimap']}")
                print(f"黄点相对像素：({first['px']:.1f}, {first['py']:.1f})")
                print(f"置信度：{first['confidence']:.3f}  来源：{first['source']}")
                print(f"世界坐标：{first['world']}")
            print(f"dry-run 结束：{frames} 帧，失败 {failures} 帧；未按任何键。")
            return EXIT_ARRIVED if failures == 0 else EXIT_NOT_ARRIVED

        # 未标定时的处理。



        # 装配统一走 loop.wiring（AGENTS.md 3.4：不留手写装配的后门）。
        app_config = load_config()
        wiring = wire_runtime(app_config)
        backend = wiring.backend
        validator = wiring.validator

        # 寻路装配（两种模式，都不需要标定地图之外的东西）：
        #
        # 1. **有 --route**：A* 多路点寻路 + 路径锁存（逐点推进）；
        # 2. **无 --route**：**直线测试模式**——把终点本身当唯一路点塞进锁存器。
        #
        # 第二种是关键改进：验证"防打转"不该依赖特定地图的路线文件。
        # 老板可能在任何地图上，而路线 JSON 只覆盖少数几张图。
        # 单点路径同样能验证锁存器的核心价值：走过头不回头、越过即到达。
        planner = None
        path_latch = PathLatch()
        if args.route:
            route_path = Path(args.route)
            if not route_path.is_file():
                print(f"路线文件不存在：{route_path}", file=sys.stderr)
                return EXIT_BAD_ARGS
            try:
                route = load_route(route_path)
                planner = build_graph(route)
            except (RouteError, GraphError) as exc:
                print(f"路线加载或建图失败：{exc}", file=sys.stderr)
                return EXIT_BAD_ARGS
            print(f"寻路模式：A* 多路点（{route.map_name}，{route.step_count} 个路点）")
        else:
            print(
                "寻路模式：直线测试（无路线文件）——"
                "终点作为唯一路点，验证越过即到达、绝不回头。"
            )

        runner = ClosedLoopRunner(
            capture=capture,
            locator=locator,
            mapper=mapper,
            backend=backend,
            validator=validator,
            strategy=make_strategy(arrival_dead_zone=max(0, args.tolerance - 1)),
            humanizer=InputHumanizer(random_source=RandomSource(seed=20261107)),
            limits=limits,
            key_state=wiring.key_state,
            watchdog=wiring.watchdog,
            planner=planner,
            path_latch=path_latch,
            # **脱困键必须走 keymap**：配置里 jump = "alt"。
            # 不传 keymap 时 runner 会退回常量兜底，虽然兜底值已改成 alt，
            # 但显式传进来才能保证"改配置即生效"。
            keymap={
                str(name): str(key) for name, key in app_config.input.keymap.items()
            },
            # 运动物理参数（方案 B）。
            motion=build_motion_config(app_config),
            # 是否启用"持续按住 + 预测刹车"。
            sustain=bool(args.sustain),
            # 决策 1：物理积分测速（默认关闭，便于 A/B 对比）。
            use_physical_model=bool(args.use_physical_model),
            tracker_config=_build_tracker_config(args),
        )
        try:
            result = runner.run(args.goal)
        except (MinimapFrameNotFound, LoopLocateError) as exc:
            print(f"闭环中定位失败：{exc}", file=sys.stderr)
            # 只抓一帧：诊断与调试图必须来自同一帧，否则框和截图对不上。
            failure_frame = capture.grab()
            diagnosis = locator.diagnose_minimap(failure_frame)
            report_diagnosis(
                diagnosis,
                failure_frame.data,
                Path(args.debug_dir),
                enable_debug=args.debug_locator,
            )
            return EXIT_NOT_ARRIVED
        # ===== 老板看得懂的中文摘要（结论先行） =====
        #
        # 为什么需要它：下面那段 JSON 是给程序读的，老板看不出
        # "走位顺不顺、按键多不多"。而"按键次数"正是判断顺滑与否的
        # 最直观指标——旧实现走 50 世界单位要按 13 次，新实现只要 1 次。
        total_presses = sum(
            1 for step in result.steps if step.key and not step.stuck
        )
        stuck_steps = sum(1 for step in result.steps if step.stuck)
        print()
        print("=" * 56)
        print("闭环结果摘要")
        print("=" * 56)
        print(f"是否到达      ：{'是' if result.arrived else '否'}")
        print(f"停止原因      ：{result.stop_reason}")
        print(f"循环轮数      ：{result.iterations}")
        print(f"方向按键次数  ：{total_presses} 次"
              f"{'  <-- 个位数即为顺滑' if total_presses < 10 else '  <-- 偏多，说明仍在点按'}")
        print(f"脱困动作次数  ：{result.step_escapes} 次跨台阶 / {result.jumps} 次小跳")
        print(f"判定卡住次数  ：{stuck_steps} 次")
        if result.final_world is not None:
            print(f"最终世界坐标  ：{result.final_world}")
            print(f"目标世界坐标  ：{args.goal}")
            print(f"位置误差      ：{result.final_world.distance_to(args.goal):.2f} 世界单位")
        print("=" * 56)
        if total_presses >= 10:
            print("提示：按键次数偏多。若真机观感也一顿一顿，说明预测刹车未生效，")
            print("      请确认命令里带了 --sustain 参数。")
        print()

        print(json.dumps(
            {
                "arrived": result.arrived,
                "stop_reason": result.stop_reason,
                "iterations": result.iterations,
                "jumps": result.jumps,
                "final_world": str(result.final_world) if result.final_world else None,
                "steps": [
                    {
                        "world": str(step.world),
                        "key": step.key,
                        "hold_seconds": step.hold_seconds,
                        "stuck": step.stuck,
                        "confidence": step.confidence,
                        "source": step.source,
                        "px": step.minimap_x,
                        "py": step.minimap_y,
                        "minimap_shift": step.minimap_shift,
                    }
                    for step in result.steps
                ],
            },
            ensure_ascii=False,
            indent=2,
        ))
        if result.arrived:
            return EXIT_ARRIVED
        if result.stop_reason == STOP_NOT_CALIBRATED:
            return EXIT_NOT_CALIBRATED
        return EXIT_NOT_ARRIVED
    finally:
        # 无条件释放：先停后端（可能已按键），再关截图。
        if backend is not None:
            try:
                backend.stop()
            except Exception:  # noqa: BLE001  (清理阶段不能再抛，否则掩盖真实退出码)
                pass
        capture.close()


if __name__ == "__main__":
    raise SystemExit(main())
