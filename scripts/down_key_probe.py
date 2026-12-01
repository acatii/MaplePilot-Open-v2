"""YOUR_CLIENT_TITLE 真机验证探针：四个独立场景（RISK-DOWN-BLOCKED）。

为什么拆成四个场景
==================

2026-11-28 老板提供了 YOUR_CLIENT_TITLE 的**准确操作机制**，纠正了我们此前的两个假设：

| 机制 | 正确做法 | 我们此前的错误假设 |
| --- | --- | --- |
| 跳跃 | `ALT` 键 | 曾配成 `altleft`（键名不同，行为可能不同） |
| 平地左右 | 只按 `Left` / `Right` | —— |
| **下跳** | **`Down` + `Alt` 同时按** | 曾以为单独按 `Down` 就该有反应 |
| 爬绳 | 在绳子附近按 `Up` / `Down` | —— |

**关键纠正**：`Down` 在平地上本来就**不该**让角色移动。此前把"按 Down 不动"
当成 bug 来排查，方向就是错的。真正的下跳需要 `Down + Alt` 组合。

所以探针必须拆场景：不同场景的前置条件不同（平地 / 平台边缘 / 已抓绳），
混在一起跑会让用户不知道该怎么摆角色。

四个场景
========

| `--scene` | 剧本 | 用户前置要求 |
| --- | --- | --- |
| `walk` | 右 0.45s -> 停 0.35s -> 左 0.45s | 角色站在平台中间 |
| `down_flat` | 按住 Down 0.45s | 角色站在平台中间 |
| `jump_down` | 按住 Down + 按 Alt，再松开 Down | 角色站在**有下层的平台边缘**，面朝空地 |
| `climb` | 按 Up / Down | **先手动抓住绳子** |

每个场景都记录三组证据：`KeyStateSnapshot`、后端调用序列、画面位移。

安全边界
========

- 只按方向键与跳跃键，不攻击、不喝药、不拾取。
- 每步之间强制松开全部键。
- 单场景最多 4 次按键动作。
- 前置判定失败时一个键都不按。
- `finally` 里无条件 `release_all()` + `backend.stop()`。

退出码
======

    0  场景执行完毕（不代表角色都动了，看 JSON 的 moved 字段）
    2  前置条件不满足（非 High 完整性 / 目标窗口完整性更高）
    3  找不到可截图窗口
    4  有步骤没产生位移（可能是预期的，见各场景说明）
    9  底层注入被系统拒绝
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture.windows import WindowsCaptureProvider  # noqa: E402
from core.config import AppConfig, load_config  # noqa: E402
from input.backend import ScreenBounds  # noqa: E402
from input.foreground import abort_message, countdown_then_verify  # noqa: E402
from input.integrity import format_integrity, read_integrity  # noqa: E402
from loop.wiring import wire_runtime  # noqa: E402
from perception.frame_io import frame_shift_px, save_frame  # noqa: E402

#: 退出码。
EXIT_OK: Final = 0
EXIT_PRECONDITION: Final = 2
EXIT_NO_WINDOW: Final = 3
EXIT_NO_MOVEMENT: Final = 4
EXIT_INJECTION: Final = 9

#: 单步按住时长的**占位符**：None 表示"运行时从配置推导"。
#:
#: **2026-11-28 真机教训**：这里曾经硬编码 0.45 秒，而看门狗阈值是
#: `2 × hold_max = 2 × 0.2 = 0.4s`，于是 0.45 > 0.4 **必然**触发看门狗，
#: 把正在正常按住的 down 键强制释放，日志报"强制释放卡键 down 已按住 0.802s"。
#:
#: 那次触发是**误报**——键并没有卡住，只是探针按得比生产配置的阈值更久。
#: 教训：探针测的是真实链路，按住时长就该**跟着真实配置走**，
#: 不能自己写死一个数，否则探针会测出一个生产环境永远不会出现的假故障。
HOLD_FROM_CONFIG: Final[None] = None


def resolve_hold(config: AppConfig) -> float:
    """按配置推导单步按住时长。

    取 `hold_max` 本身：这是生产环境单次按键的最长时长。
    探针按这么久既贴近真实，又不会越过看门狗的 `2 × hold_max` 阈值
    （留了整整一倍的余量）。
    """
    return float(config.input.hold_max)
#: 每步之间的静置时间（秒），让游戏动画稳定。
SETTLE_SECONDS: Final[float] = 0.35
#: 位移判定阈值（像素）。低于此值视为"没动"。
MOVE_THRESHOLD_PX: Final[float] = 2.0

#: 按回车后给用户切窗口的缓冲时间（秒）。
#:
#: 为什么必须有：用户在 PowerShell 里敲回车时，**前台窗口是 PowerShell**。
#: 若不等待，脚本立刻按键，按键全部打进命令行——轻则测试无效，
#: 重则在命令行里敲进 `d`、`z`、`2` 这类字符，甚至触发意外的历史命令。
COUNTDOWN_SECONDS: Final[int] = 5


@dataclass(frozen=True, slots=True)
class Scene:
    """一个验证场景：剧本 + 前置要求 + 预期。"""

    name: str
    #: 人类可读的场景说明。
    summary: str
    #: 用户必须先把角色摆成什么样。
    setup: str
    #: 本场景**预期**看到什么（用来判断结果是否正常）。
    expectation: str
    #: 按键步骤：每步是 (语义键集合, 按住时长, 本步结束后是否全部松开)。
    #:
    #: `release_after=False` 用于需要**跨步保持**按住的动作。
    #: 典型是下跳：Down 必须全程按住，中间只插入 Alt 的按下与松开。
    #: 若每步都松开，就变成"按 Down、松开、再按 Down+Alt"，不是真正的下跳。
    steps: tuple[tuple[frozenset[str], float, bool], ...]


#: 四个场景的完整定义。
SCENES: Final[dict[str, Scene]] = {
    "walk": Scene(
        name="walk",
        summary="平地左右走",
        setup="请把角色放在平台中间，左右两边都有空地（至少能走两步）。",
        expectation=(
            "角色应先向右移动、停顿、再向左移动。"
            "两段都应有明显位移；若只有一边动，说明反向键切换有问题。"
        ),
        steps=(
            (frozenset({"right"}), HOLD_FROM_CONFIG, True),
            (frozenset({"left"}), HOLD_FROM_CONFIG, True),
        ),
    ),
    "down_flat": Scene(
        name="down_flat",
        summary="平地单独按 Down",
        setup="请把角色放在平台中间。",
        expectation=(
            "角色**不应该移动**——YOUR_CLIENT_TITLE 里 Down 在平地上没有动作，"
            "下跳必须 Down + Alt 组合。本场景验证的是：按键系统不崩、不卡死、"
            "松手后状态干净。位移接近 0 是**正确**结果。"
        ),
        steps=((frozenset({"down"}), HOLD_FROM_CONFIG, True),),
    ),
    "jump_down": Scene(
        name="jump_down",
        summary="下跳（Down + Alt）",
        setup=(
            "请把角色放在**有下一层的平台边缘**，面朝空地，"
            "确保下方有可以落脚的平台。不要在平地中间做这个动作。"
        ),
        expectation=(
            "角色应向下跳落到下一层平台，位移应明显大于阈值。"
            "若位移接近 0，说明 Down + Alt 组合没有生效——这才是真正的 bug。"
        ),
        # 关键：Down 全程按住（前两步 release_after=False），
        # Alt 在 Down 按住期间插入按下与松开，最后一步才松 Down。
        # 实际发出的键序：
        #   press down -> press alt -> release alt -> release down
        steps=(
            (frozenset({"down"}), HOLD_FROM_CONFIG, False),
            (frozenset({"down", "jump"}), HOLD_FROM_CONFIG, False),
            (frozenset({"down"}), HOLD_FROM_CONFIG, True),
        ),
    ),
    "climb": Scene(
        name="climb",
        summary="爬绳",
        setup=(
            "请**先手动操作**角色抓住一根绳子（走到绳子位置按 Up 抓住），"
            "然后回到本窗口按回车继续。爬绳过程中不要碰键盘鼠标。"
        ),
        expectation=(
            "角色应沿绳子向上移动，位移应明显。"
            "若不动，可能是没真正抓住绳子，或 Up 键没有生效。"
        ),
        steps=(
            (frozenset({"up"}), HOLD_FROM_CONFIG, True),
            (frozenset({"up"}), HOLD_FROM_CONFIG, True),
        ),
    ),
}


def _resolve_steps(
    scene: Scene, hold_seconds: float
) -> tuple[tuple[frozenset[str], float, bool], ...]:
    """把场景里"从配置取"的占位时长替换成实际秒数。"""
    return tuple(
        (keys, hold_seconds if hold is HOLD_FROM_CONFIG else float(hold), release_after)
        for keys, hold, release_after in scene.steps
    )


def _print_scene_brief(
    scene: Scene,
    keymap: dict[str, str],
    steps: tuple[tuple[frozenset[str], float, bool], ...],
) -> None:
    """在按键前把"该把角色放哪"讲清楚。"""
    print("=" * 70)
    print(f"场景：{scene.summary}（--scene {scene.name}）")
    print("=" * 70)
    print(f"【前置要求】{scene.setup}")
    print(f"【预期结果】{scene.expectation}")
    print("【按键剧本】")
    for index, (keys, hold, release_after) in enumerate(steps, start=1):
        names = " + ".join(f"{k}（{keymap.get(k, k)}）" for k in sorted(keys))
        tail = "" if release_after else "  ← 本步结束**不松开**"
        print(f"  {index}. {names}  按住 {hold:.2f}s{tail}")
    print("-" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="YOUR_CLIENT_TITLE 真机验证探针（四场景）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="场景说明：\n"
        + "\n".join(
            f"  {name:10s} {scene.summary} —— {scene.setup}"
            for name, scene in SCENES.items()
        ),
    )
    parser.add_argument(
        "--scene",
        choices=sorted(SCENES),
        default="walk",
        help="要执行的验证场景（默认 walk）",
    )
    parser.add_argument("--title", default=None, help="窗口标题关键字，默认用配置值")
    parser.add_argument("--out", default=None, help="证据目录，默认 .tmp/down_key_probe")
    parser.add_argument(
        "--dry-run", action="store_true", help="只打印剧本与配置，不按键"
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="跳过按键前的确认提示（无人值守时用）",
    )
    args = parser.parse_args(argv)

    config = load_config()
    title = args.title or config.window.title_keyword
    out_dir = Path(args.out) if args.out else ROOT / ".tmp" / "down_key_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = SCENES[args.scene]
    keymap = {str(k): str(v) for k, v in config.input.keymap.items()}
    # 按住时长跟配置走，不写死：否则探针会越过看门狗阈值造出假故障。
    hold_seconds = resolve_hold(config)
    steps = _resolve_steps(scene, hold_seconds)

    report: dict[str, object] = {
        "scene": scene.name,
        "summary": scene.summary,
        "setup": scene.setup,
        "expectation": scene.expectation,
        "steps_planned": [
            {"keys": sorted(keys), "hold_seconds": hold, "release_after": release_after}
            for keys, hold, release_after in steps
        ],
        "hold_seconds": hold_seconds,
        "settle_seconds": SETTLE_SECONDS,
        "move_threshold_px": MOVE_THRESHOLD_PX,
        "title_keyword": title,
        "release_opposite_first": config.input.release_opposite_first,
        "overlap_ms": config.input.overlap_ms,
        "opposite_gap_ms": config.input.opposite_gap_ms,
        "keymap": keymap,
    }

    if args.dry_run:
        _print_scene_brief(scene, keymap, steps)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("dry-run：未按键。")
        return EXIT_OK

    info = read_integrity()
    print(format_integrity(info))
    report["integrity"] = {
        "level_name": info.level_name,
        "injectable": info.injectable,
    }
    if not info.injectable:
        print("拒绝执行：当前进程未达 High 完整性级别。", file=sys.stderr)
        print("请用管理员权限启动本脚本。", file=sys.stderr)
        return EXIT_PRECONDITION

    _print_scene_brief(scene, keymap, steps)

    # 先绑窗口：后续的前台校验需要知道目标 hwnd。
    try:
        capture = WindowsCaptureProvider(title)
    except Exception as exc:  # noqa: BLE001 - 统一映射为退出码
        print(f"找不到可截图窗口：{exc}", file=sys.stderr)
        return EXIT_NO_WINDOW
    window = capture.window_info()

    if not args.yes:
        print("请先按上面的要求摆好角色。")
        print("准备好后按【回车】，随后会有 5 秒倒计时让你切回游戏窗口。")
        print("按 Ctrl+C 取消。")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消，未按键。")
            capture.close()
            return EXIT_OK

    # 倒计时：给用户切回游戏窗口的时间。这一步不能省——
    # 敲回车时前台是 PowerShell，不等待的话按键会全打进命令行。
    ok, detail = countdown_then_verify(
        window.hwnd, title, seconds=COUNTDOWN_SECONDS, skip=args.yes
    )
    report["foreground_check"] = detail
    if not ok:
        print(abort_message(detail), file=sys.stderr)
        capture.close()
        return EXIT_PRECONDITION

    # bounds 用真实客户区尺寸：它不该写进配置文件（换分辨率就失效）。
    window = capture.window_info()
    wiring = wire_runtime(
        config, bounds=ScreenBounds(width=window.width, height=window.height)
    )
    backend = wiring.backend
    key_state = wiring.key_state
    watchdog = wiring.watchdog
    steps: list[dict[str, object]] = []
    report["steps"] = steps
    report["wiring"] = wiring.describe()

    try:
        # capture.grab() 返回的是 Frame 对象，数组在 .data 上。
        # 2026-11-28 真机事故：曾把 Frame 直接传给 cv2.imwrite，跑到这一步就崩。
        # 现在统一走 perception.frame_io：存图失败只记 warning，绝不崩掉测试。
        baseline = capture.grab()
        save_frame(baseline, out_dir / "00_baseline.png")

        prev_frame = baseline
        for index, (keys, hold, release_after) in enumerate(steps, start=1):
            entry: dict[str, object] = {
                "step": index,
                "keys": sorted(keys),
                "hold_seconds": hold,
                "release_after": release_after,
            }
            entry["snapshot_before"] = _snapshot_dict(key_state.snapshot())
            calls_before = _backend_call_count(backend)

            # 走 KeyStateManager：轴互斥、复合键重叠、反向键间隙都在这里发生。
            key_state.sync(keys)
            watchdog.observe()
            time.sleep(hold)
            if release_after:
                key_state.sync([])
            time.sleep(SETTLE_SECONDS)

            entry["snapshot_after"] = _snapshot_dict(key_state.snapshot())
            entry["watchdog"] = watchdog.check().describe()
            entry["backend_calls"] = _backend_call_count(backend) - calls_before
            if _backend_call_count(backend) >= 0:
                entry["backend_trace"] = _recent_calls(backend, entry["backend_calls"])

            after = capture.grab()
            shot = out_dir / f"{index:02d}_{'_'.join(sorted(keys))}.png"
            entry["screenshot_saved"] = save_frame(after, shot)
            entry["screenshot"] = str(shot.relative_to(ROOT))

            shift = frame_shift_px(prev_frame, after)
            entry["shift_px"] = None if np.isnan(shift) else round(shift, 2)
            entry["moved"] = bool(not np.isnan(shift) and shift >= MOVE_THRESHOLD_PX)
            steps.append(entry)
            prev_frame = after

        moved = [s["step"] for s in steps if s["moved"]]
        stuck = [s["step"] for s in steps if not s["moved"]]
        report["moved_steps"] = moved
        report["stuck_steps"] = stuck
        report["verdict"] = _verdict(scene, steps)

        print(json.dumps(report, ensure_ascii=False, indent=2))
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n证据已写入：{out_dir}")
        print(f"结论：{report['verdict']}")
        # down_flat 场景预期"不动"，因此不能把 stuck 当作失败。
        expected_stuck = scene.name == "down_flat"
        return EXIT_OK if (moved or expected_stuck) else EXIT_NO_MOVEMENT
    except Exception as exc:  # noqa: BLE001
        report["error"] = str(exc)
        print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr)
        return EXIT_INJECTION
    finally:
        # 收尾必须真的松开所有键：退出时留着键按着就是暴走事故。
        try:
            key_state.release_all(reason="探针结束")
        except Exception:  # noqa: BLE001
            pass
        try:
            backend.stop()
        except Exception:  # noqa: BLE001
            pass
        capture.close()


def _verdict(scene: Scene, steps: list[dict[str, object]]) -> str:
    """根据场景与实测位移给出人话结论。"""
    moved = [s for s in steps if s["moved"]]
    if scene.name == "down_flat":
        if not moved:
            return "正常：Down 在平地上没有动作，符合 YOUR_CLIENT_TITLE 机制；按键系统未卡死。"
        return "意外：Down 在平地上产生了位移。请记录此现象。"
    if not moved:
        return "异常：本场景预期应有位移，但一步都没动。请把 JSON 交回分析。"
    if scene.name == "jump_down":
        return "正常：Down + Alt 触发了下跳并产生位移。"
    if scene.name == "climb":
        return "正常：Up 键使角色沿绳子移动。"
    return f"正常：{len(moved)}/{len(steps)} 步产生位移。"


def _snapshot_dict(snapshot) -> dict[str, object]:
    """把 KeyStateSnapshot 转成可 JSON 化的字典。"""
    return {
        "pressed": sorted(snapshot.pressed),
        "pressed_semantic": sorted(snapshot.pressed_semantic),
        "axis_holders": dict(snapshot.axis_holders),
        "total_presses": snapshot.total_presses,
        "total_releases": snapshot.total_releases,
        "axis_conflicts": snapshot.axis_conflicts,
    }


def _backend_call_count(backend) -> int:
    """取后端的累计调用次数（用于证明按键确实发出去了）。"""
    recorder = getattr(backend, "calls", None)
    return len(recorder) if recorder is not None else -1


def _recent_calls(backend, count: int) -> list[object]:
    """取最近若干次后端调用，用于核对键序（复合键是否真的重叠）。"""
    recorder = getattr(backend, "calls", None)
    if not recorder or count <= 0:
        return []
    return [list(item) if isinstance(item, tuple) else item for item in recorder[-count:]]





if __name__ == "__main__":
    raise SystemExit(main())