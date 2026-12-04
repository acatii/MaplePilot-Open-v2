"""随机游走探针：在地图内随机选目标，分段闭环走位，检验防卡死能力。

设计见 .tmp/random_walk_design.md；安全边界：
- 每段目标距离 <=64 world（实测 16 world/步、MAX_ITERATIONS=5，留 1 步脱困余量）；
- 目标在地图 bounds 内缩 40 world，且距传送门 >=40 world（避开 0.76px 图标偏移）；
- 复用 ClosedLoopRunner：连续 3 次卡住 -> kill switch；段级连续 2 次失败 -> 全局停止；
- --dry-run 只生成目标、不打开窗口、不按键（冒烟用）。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable
from typing import Final

from behavior.input_humanizer import InputHumanizer
from behavior.random_source import RandomSource
from capture.windows import CaptureNotAvailableError, WindowsCaptureProvider
from core.config import load_config
from decision.strategy import make_strategy
from input.foreground import abort_message, countdown_then_verify
from input.integrity import format_integrity, read_integrity
from loop.layered_locator import LayeredSelfLocator, LayeredSelfLocatorAdapter
from loop.runner import (
    MAX_ITERATIONS,
    MAX_KEY_HOLD_SECONDS,
    STOP_STUCK,
    ClosedLoopRunner,
    LoopLimits,
)
from loop.wiring import wire_runtime
from spatial.coordinate import Coordinate
from spatial.minimap_map import (
    AffineMinimapMapper,
    MapBounds,
    MinimapCalibration,
    NotCalibratedError,
    measured_calibration_table,
)

#: 默认地图 bounds（神秘岛 - 王冠之地）。
DEFAULT_BOUNDS: Final[MapBounds] = MapBounds(-940, -866, 940, 240)
#: 传送门坐标（用于避让 0.76px 图标偏移区域）。
PORTALS: Final[tuple[tuple[float, float], ...]] = (
    (-538.0, -539.0),
    (-729.0, -538.0),
    (-633.0, -523.0),
    (-863.0, -29.0),
)
DEFAULT_SEGMENTS: Final[int] = 20
DEFAULT_MARGIN: Final[int] = 40
DEFAULT_MAX_DISTANCE: Final[int] = 64
DEFAULT_MIN_DISTANCE: Final[int] = 16
DEFAULT_MAX_FAILURES: Final[int] = 2
DEFAULT_SLEEP_BETWEEN: Final[float] = 0.4
PORTAL_CLEARANCE: Final[float] = 40.0

EXIT_OK: Final[int] = 0
EXIT_BAD_ARGS: Final[int] = 1
EXIT_NOT_ADMIN: Final[int] = 2
EXIT_NO_WINDOW: Final[int] = 3
EXIT_SAFETY_STOP: Final[int] = 4
EXIT_NOT_CALIBRATED: Final[int] = 5
#: 前台校验失败：游戏不在前台，拒绝按键。
EXIT_NOT_FOREGROUND: Final[int] = 6


def generate_target(
    rng: random.Random,
    current: Coordinate,
    *,
    bounds: MapBounds = DEFAULT_BOUNDS,
    portals: tuple[tuple[float, float], ...] = PORTALS,
    margin: int = DEFAULT_MARGIN,
    min_distance: int = DEFAULT_MIN_DISTANCE,
    max_distance: int = DEFAULT_MAX_DISTANCE,
    max_attempts: int = 500,
) -> Coordinate:
    """生成一个随机目标：bounds 内缩、距传送门 >=40、距当前位置 16~64 world。"""
    x_min = int(math.ceil(bounds.min_x + margin))
    x_max = int(math.floor(bounds.max_x - margin))
    y_min = int(math.ceil(bounds.min_y + margin))
    y_max = int(math.floor(bounds.max_y - margin))
    for _ in range(max_attempts):
        # 围绕当前位置采样环带（16~64），再拒绝越界/离传送门过近的点，命中率远高于全图均匀采样。
        radius = rng.uniform(float(min_distance), float(max_distance))
        angle = rng.uniform(0.0, 2.0 * math.pi)
        cx = int(round(current.x + radius * math.cos(angle)))
        cy = int(round(current.y + radius * math.sin(angle)))
        if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
            continue
        target = Coordinate.map_point(cx, cy)
        if current.distance_to(target) > max_distance:
            continue
        # 16 world = 1 小地图像素；若 dx/dy 任一分量 <16，按键无法产生像素级移动，
        # 目标会变成"量化不可达"（例如 dx=9、dy=2，走不出 1px）。
        if max(abs(cx - current.x), abs(cy - current.y)) < 16:
            continue
        if any(math.hypot(cx - px, cy - py) < PORTAL_CLEARANCE for px, py in portals):
            continue
        return target
    raise RuntimeError("无法生成满足约束的随机目标（检查 bounds/距离/传送门参数）")


def evaluate_segment(
    result,
    failure_streak: int,
    *,
    max_failures: int = DEFAULT_MAX_FAILURES,
) -> tuple[int, str | None]:
    """段级安全判定：返回 (新的连续失败数, 停止原因 or None)。"""
    stop_reason = str(getattr(result, "stop_reason", ""))
    arrived = bool(getattr(result, "arrived", False))
    if stop_reason.startswith(STOP_STUCK):
        return failure_streak, "连续卡住安全停止"
    if arrived:
        return 0, None
    streak = failure_streak + 1
    if streak >= max_failures:
        return streak, f"连续 {streak} 段失败"
    return streak, None


def resolve_segment_start(
    result,
    locate_fn: Callable[[], Coordinate],
) -> tuple[Coordinate | None, str | None]:
    """确定下一段起点：final_world 可用则直接用；为 None 时重新定位，失败返回停止原因（不猜）。

    背景：段失败（如卡住）时 result.final_world 可能为 None，但角色实际已被移动；
    若继续用旧 current 生成下一段目标，会从错误起点出发。
    """
    final_world = getattr(result, "final_world", None)
    if final_world is not None:
        return final_world, None
    try:
        return locate_fn(), None
    except Exception as exc:  # noqa: BLE001 - 重新定位失败必须安全停止
        return None, f"段间重新定位失败：{exc}"


def parse_content_size(text: str) -> tuple[int, int]:
    try:
        width_text, height_text = text.lower().split("x")
        width, height = int(width_text), int(height_text)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(f"content-size 必须是 WxH：{text!r}") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"content-size 必须为正：{text!r}")
    return width, height


def build_mapper(args: argparse.Namespace):
    if args.use_calibration_table:
        table = measured_calibration_table()
        width, height = args.content_size
        return AffineMinimapMapper(table, map_id=args.map_id, content_size=(width, height))
    provided = [args.origin_x, args.origin_y, args.scale_x, args.scale_y]
    if any(v is None for v in provided):
        raise SystemExit(
            "需要 --use-calibration-table 或同时给出 "
            "--origin-x --origin-y --scale-x --scale-y"
        )
    return AffineMinimapMapper(
        MinimapCalibration(
            origin_x=float(args.origin_x),
            origin_y=float(args.origin_y),
            scale_x=float(args.scale_x),
            scale_y=float(args.scale_y),
            flip_y=False,
        )
    )


def _dry_run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    current = Coordinate.map_point(int(args.start_x), int(args.start_y))
    segments = []
    for index in range(1, args.segments + 1):
        target = generate_target(
            rng,
            current,
            margin=args.margin,
            max_distance=args.max_distance,
        )
        segments.append(
            {
                "segment": index,
                "start": str(current),
                "target": str(target),
                "distance": current.distance_to(target),
            }
        )
        current = target
    print(json.dumps({"dry_run": True, "segments": segments}, ensure_ascii=False, indent=2))
    print(f"dry-run 完成：{len(segments)} 段目标已生成；未打开窗口、未按键。")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="随机游走探针（分段随机目标 + 闭环走位）")
    parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--sleep-between", type=float, default=DEFAULT_SLEEP_BETWEEN)
    parser.add_argument("--max-failures", type=int, default=DEFAULT_MAX_FAILURES)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    parser.add_argument("--max-distance", type=int, default=DEFAULT_MAX_DISTANCE)
    parser.add_argument("--dry-run", action="store_true", help="只生成目标，不打开窗口/不按键")
    parser.add_argument("--start-x", type=int, default=84, help="dry-run 起点 x")
    parser.add_argument("--start-y", type=int, default=-11, help="dry-run 起点 y")
    parser.add_argument("--use-calibration-table", action="store_true")
    parser.add_argument("--map-id", default="神秘岛 - 王冠之地")
    parser.add_argument("--content-size", type=parse_content_size, default=(124, 85))
    parser.add_argument("--origin-x", type=float, default=None)
    parser.add_argument("--origin-y", type=float, default=None)
    parser.add_argument("--scale-x", type=float, default=None)
    parser.add_argument("--scale-y", type=float, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="跳过回车确认与倒计时（无人值守时用；仍会校验前台窗口）",
    )
    args = parser.parse_args(argv)

    if args.segments < 1:
        print("--segments 必须 >=1", file=sys.stderr)
        return EXIT_BAD_ARGS
    if not 1 <= args.max_iterations <= MAX_ITERATIONS:
        print(f"--max-iterations 必须落在 [1,{MAX_ITERATIONS}]", file=sys.stderr)
        return EXIT_BAD_ARGS

    if args.dry_run:
        return _dry_run(args)

    info = read_integrity()
    print(format_integrity(info))
    if not info.injectable:
        print("拒绝执行：当前进程未达 High 完整性级别。", file=sys.stderr)
        return EXIT_NOT_ADMIN

    try:
        mapper = build_mapper(args)
    except NotCalibratedError as exc:
        print(f"标定表读取失败：{exc}", file=sys.stderr)
        return EXIT_NOT_CALIBRATED

    try:
        capture = WindowsCaptureProvider(args.title)
    except CaptureNotAvailableError as exc:
        print(f"找不到可截图窗口：{exc}", file=sys.stderr)
        return EXIT_NO_WINDOW

    # 按键前必须确认游戏在前台：本脚本此前**完全不等用户**，
    # 一旦窗口没切过去，按键会全部打进 PowerShell 命令行。
    window = capture.window_info()
    if not args.no_wait:
        print("即将开始随机游走。请把游戏窗口切到前台。")
        print("按【回车】后会有 5 秒倒计时供你切换窗口。")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("已取消，未按键。")
            capture.close()
            return EXIT_OK
    ok, fg_detail = countdown_then_verify(
        window.hwnd, args.title or "", seconds=5, skip=args.no_wait
    )
    if not ok:
        print(abort_message(fg_detail), file=sys.stderr)
        capture.close()
        return EXIT_NOT_FOREGROUND

    backend = None
    try:
        # 装配统一走 loop.wiring（AGENTS.md 3.4：不留手写装配的后门）。
        # 配置里读不到的部分（迭代次数、容差）仍由命令行覆盖，但安全上限
        # 一律由 LoopLimits 在构造时校验，命令行只能调小。
        wiring = wire_runtime(load_config())
        backend = wiring.backend
        validator = wiring.validator
        locator = LayeredSelfLocatorAdapter(
            LayeredSelfLocator(mapper=mapper, fallback_to_structure=False)
        )
        limits = LoopLimits(
            max_iterations=args.max_iterations,
            max_key_hold_seconds=MAX_KEY_HOLD_SECONDS,
            arrival_tolerance=args.tolerance,
        )
        runner = ClosedLoopRunner(
            capture=capture,
            locator=locator,
            mapper=mapper,
            backend=backend,
            validator=validator,
            strategy=make_strategy(arrival_dead_zone=max(0, args.tolerance - 1)),
            humanizer=InputHumanizer(random_source=RandomSource(seed=args.seed)),
            limits=limits,
            key_state=wiring.key_state,
            watchdog=wiring.watchdog,
            # 保命层：血条读取器与守卫由 wiring 统一装配（未注入时内部跳过）。
            hp_reader=wiring.hp_reader,
            survival=wiring.survival,
        )
        rng = random.Random(args.seed)
        current = None
        segments_out = []
        failure_streak = 0
        stop_reason = None
        for index in range(1, args.segments + 1):
            if validator.kill_switch_engaged:
                stop_reason = "kill switch 已触发"
                break
            if current is None:
                fix = locator.locate(capture.grab())
                current = mapper.to_world(*fix.as_map_input())
            target = generate_target(
                rng, current, margin=args.margin, max_distance=args.max_distance
            )
            result = runner.run(target)
            segments_out.append(
                {
                    "segment": index,
                    "start": str(current),
                    "target": str(target),
                    "arrived": result.arrived,
                    "iterations": result.iterations,
                    "jumps": result.jumps,
                    "final_world": str(result.final_world) if result.final_world else None,
                    "stop_reason": result.stop_reason,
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
                            "escape_kind": step.escape_kind,
                        }
                        for step in result.steps
                    ],
                }
            )
            next_current, relocate_error = resolve_segment_start(
                result,
                lambda: mapper.to_world(*locator.locate(capture.grab()).as_map_input()),
            )
            if relocate_error is not None:
                stop_reason = relocate_error
                break
            if next_current is not None:
                current = next_current
            failure_streak, stop_reason = evaluate_segment(
                result, failure_streak, max_failures=args.max_failures
            )
            if stop_reason:
                break
            if index < args.segments:
                time.sleep(args.sleep_between)
        summary = {
            "segments_run": len(segments_out),
            "segments_requested": args.segments,
            "arrived_count": sum(1 for s in segments_out if s["arrived"]),
            "stuck_count": sum(
                1 for s in segments_out for step in s["steps"] if step["stuck"]
            ),
            "stop_reason": stop_reason,
            "kill_switch_engaged": validator.kill_switch_engaged,
            "segments": segments_out,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if stop_reason is not None:
            return EXIT_SAFETY_STOP
        return EXIT_OK
    finally:
        if backend is not None:
            try:
                backend.stop()
            except Exception:  # noqa: BLE001
                pass
        capture.close()


if __name__ == "__main__":
    raise SystemExit(main())
