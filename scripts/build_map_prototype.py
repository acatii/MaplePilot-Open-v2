"""在线拼接建图命令行壳：抓 2~3 帧真实客户端画面，拼成一张图并落盘。

本文件现在只负责**抓帧、交互与命令行**；所有数学与图像处理都在
`spatial.map_stitch`（2026-11-28 从本脚本正式落地，见 `AGENTS.md` 3.4）。
这样核心逻辑可以被单元测试直接 `import` 覆盖，不再依赖 `importlib` 动态加载脚本。

设计（复用现有模块，不新增感知/定位逻辑）
==========================================
| 环节 | 复用的现有模块 | 说明 |
| --- | --- | --- |
| 截屏 | `capture.windows.WindowsCaptureProvider` | GDI + ctypes，无第三方库 |
| 小地图锁定 | `perception.self_locator.MinimapPipeline.lock` | 第一层：白框 BBox |
| 角色标记 | `perception.self_locator.MinimapPipeline.find_marker` | 第二层：双色相质心 |
| 三层编排 | `loop.layered_locator.LayeredSelfLocator` | 串起 lock + find_marker |
| 世界坐标 | `spatial.minimap_map.MinimapToWorldMapper` | 第三层：像素 -> world（未标定则拒绝） |
| 拼接 | `spatial.map_stitch` | 相位相关位移估计 + 羽化融合 |

用法
----
    # 交互模式：你走一步、按一次回车，脚本抓一帧（推荐，最稳）
    .venv/Scripts/python.exe scripts/build_map_prototype.py --interactive

    # 自动模式：每隔 N 秒抓一帧，你自己控制走动节奏
    .venv/Scripts/python.exe scripts/build_map_prototype.py --frames 3 --interval 1.5

    # 只看当前帧能锁定到什么（不拼接、不落盘）
    .venv/Scripts/python.exe scripts/build_map_prototype.py --probe-only

退出码
------
    0  拼接成功，PNG 已写出
    1  参数错误
    2  帧数不足（少于 2 帧）
    3  找不到可截图窗口
    4  拼接失败（位移估计置信度不足 / 全部帧无效）

安全边界
--------
本脚本**只读**：只截图，绝不注入任何按键/鼠标事件（当前进程完整性级别为 Low，
本来也无法向 High 的客户端注入）。走动完全由用户手动完成。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from capture.provider import Frame
from capture.windows import DEFAULT_WINDOW_TITLES, CaptureNotAvailableError, WindowsCaptureProvider
from loop.layered_locator import LayeredSelfLocator
from perception.self_locator import MinimapFrameNotFound
from spatial.map_stitch import (
    MIN_PHASE_RESPONSE,
    StitchStep,
    load_images,
    stitch,
    write_png,
)

EXIT_OK: Final[int] = 0
EXIT_BAD_ARGS: Final[int] = 1
EXIT_NOT_ENOUGH_FRAMES: Final[int] = 2
EXIT_NO_WINDOW: Final[int] = 3
EXIT_STITCH_FAILED: Final[int] = 4

DEFAULT_OUTPUT: Final[str] = ".tmp/map_stitch_prototype.png"


@dataclass(frozen=True)
class FrameSample:
    """一帧样本：原始画面 + 本帧定位结果（定位失败时 locator 字段为 None）。"""

    index: int
    frame: Frame
    marker: tuple[float, float] | None
    minimap: tuple[int, int, int, int] | None


def sample_frame(
    provider: WindowsCaptureProvider,
    locator: LayeredSelfLocator,
    index: int,
) -> FrameSample:
    """抓一帧并尝试定位。定位失败不致命——拼接只依赖像素，定位仅作参考信息。"""
    frame = provider.grab()
    marker: tuple[float, float] | None = None
    minimap: tuple[int, int, int, int] | None = None
    try:
        fix = locator.locate_marker(frame)
        marker = (round(float(fix.px), 2), round(float(fix.py), 2))
    except MinimapFrameNotFound:
        marker = None
    try:
        lock = locator.lock_minimap(frame)
        content = lock.content
        minimap = (content.left, content.top, content.width, content.height)
    except MinimapFrameNotFound:
        minimap = None
    return FrameSample(index=index, frame=frame, marker=marker, minimap=minimap)


def stitch_samples(
    samples: list[FrameSample],
) -> tuple[np.ndarray | None, list[StitchStep]]:
    """把 FrameSample 列表转成裸数组交给 `spatial.map_stitch.stitch`。

    这一层只做"剥掉 Frame 外壳"的转换，不含任何图像算法——
    算法全部在 spatial 里，避免再次出现"逻辑住在 scripts/"的病根。
    """
    return stitch([sample.frame.data for sample in samples])


def probe_only(provider: WindowsCaptureProvider, locator: LayeredSelfLocator) -> int:
    """只报告当前帧的定位结果，不拼接、不落盘。"""
    sample = sample_frame(provider, locator, 0)
    print(f"窗口：{provider.title}  {sample.frame.width}x{sample.frame.height}")
    print(f"小地图内容区：{sample.minimap}")
    print(f"角色标记（小地图像素）：{sample.marker}")
    return EXIT_OK


def save_frame_png(sample: FrameSample, directory: Path) -> Path:
    """把一帧原始画面存成 PNG（RGB 转换由 write_png 负责）。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"frame_{sample.index + 1:02d}.png"
    write_png(path, sample.frame.data)
    return path


def capture_loop(
    provider: WindowsCaptureProvider,
    locator: LayeredSelfLocator,
    count: int,
    interval: float,
    interactive: bool,
    save_dir: Path | None = None,
    delay: float = 0.0,
) -> list[FrameSample]:
    """按交互或定时方式抓 count 帧。"""
    samples: list[FrameSample] = []
    if delay > 0:
        print(f"倒计时 {delay:.0f} 秒后开始抓帧，现在请开始走动……")
        time.sleep(delay)
    for i in range(count):
        if interactive:
            if i == 0:
                prompt = "请走到新位置后按回车抓帧"
            else:
                prompt = f"请再走一小段后按回车抓第 {i + 1} 帧"
            input(f"[{i + 1}/{count}] {prompt}（Ctrl+C 中止）... ")
        elif i > 0:
            time.sleep(interval)
        sample = sample_frame(provider, locator, i)
        samples.append(sample)
        marker_text = f"{sample.marker}" if sample.marker else "定位失败"
        saved = ""
        if save_dir is not None:
            saved = f"  -> {save_frame_png(sample, save_dir).name}"
        print(f"  已抓第 {i + 1} 帧  标记={marker_text}{saved}")
    return samples


def load_frames(directory: Path) -> list[FrameSample]:
    """从目录读取已保存的 frame_*.png，按文件名排序构造样本（离线复算用）。"""
    samples: list[FrameSample] = []
    for i, rgb in enumerate(load_images(directory)):
        samples.append(
            FrameSample(
                index=i,
                frame=Frame(data=rgb, source=str(directory), captured_at=0.0),
                marker=None,
                minimap=None,
            )
        )
    return samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在线拼接建图最小原型（只截图，绝不按键）",
    )
    parser.add_argument("--frames", type=int, default=3, help="抓取帧数（默认 3）")
    parser.add_argument(
        "--interval",
        type=float,
        default=1.5,
        help="自动模式下相邻帧间隔秒数（默认 1.5）",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互模式：每次按回车抓一帧，由你控制走动节奏（推荐）",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="抓第一帧前的倒计时秒数（给你留出开始走动的时间，默认 0）",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"拼图输出路径（默认 {DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="只报告当前帧定位结果，不拼接不落盘",
    )
    parser.add_argument(
        "--save-frames",
        default=None,
        metavar="DIR",
        help="把每帧原始截图另存到该目录（留证与事后复算）",
    )
    parser.add_argument(
        "--from-frames",
        default=None,
        metavar="DIR",
        help="不从窗口抓帧，直接读取该目录下的 frame_*.png 复算（离线复现）",
    )
    return parser


def report_and_write(samples: list[FrameSample], output: Path) -> int:
    """拼接 samples、打印每步位移、写出 PNG，返回退出码。"""
    print()
    print("估计相邻帧位移（相位相关）：")
    canvas, steps = stitch_samples(samples)
    for step in steps:
        verdict = "采用" if step.accepted else "丢弃"
        print(
            f"  帧{step.from_index + 1} -> 帧{step.to_index + 1}: "
            f"dx={step.dx:+.2f} dy={step.dy:+.2f} "
            f"response={step.response:.4f} [{verdict}]"
        )

    if canvas is None:
        print("错误：拼接失败（画布尺寸非法）", file=sys.stderr)
        return EXIT_STITCH_FAILED

    accepted = sum(1 for s in steps if s.accepted)
    if accepted == 0:
        print(
            f"错误：没有任何一步位移通过阈值 response>={MIN_PHASE_RESPONSE}，"
            "说明帧间几乎没有重叠或画面被 UI 主导",
            file=sys.stderr,
        )
        return EXIT_STITCH_FAILED

    output.parent.mkdir(parents=True, exist_ok=True)
    if not write_png(output, canvas):
        print(f"错误：写出失败：{output}", file=sys.stderr)
        return EXIT_STITCH_FAILED

    print()
    print(f"拼图已写出：{output.resolve()}")
    print(f"尺寸：{canvas.shape[1]}x{canvas.shape[0]}  采用 {accepted}/{len(steps)} 步位移")
    for sample in samples:
        print(f"  帧{sample.index + 1} 标记={sample.marker} 小地图={sample.minimap}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = Path(args.output)

    # 离线复算：不打开窗口，直接读已保存的帧
    if args.from_frames:
        samples = load_frames(Path(args.from_frames))
        if len(samples) < 2:
            print(
                f"错误：{args.from_frames} 下有效帧不足 2 帧（{len(samples)}）",
                file=sys.stderr,
            )
            return EXIT_NOT_ENOUGH_FRAMES
        print(f"离线复算：读取 {len(samples)} 帧自 {Path(args.from_frames).resolve()}")
        return report_and_write(samples, output)

    if args.frames < 2:
        print(f"错误：--frames 至少为 2（当前 {args.frames}）", file=sys.stderr)
        return EXIT_BAD_ARGS

    try:
        provider = WindowsCaptureProvider(DEFAULT_WINDOW_TITLES)
    except CaptureNotAvailableError as exc:
        print(f"错误：找不到可截图窗口：{exc}", file=sys.stderr)
        return EXIT_NO_WINDOW

    locator = LayeredSelfLocator()
    try:
        info = provider.window_info()
        print(f"窗口：{provider.title}  {info.width}x{info.height}")
        if args.probe_only:
            return probe_only(provider, locator)

        save_dir = Path(args.save_frames) if args.save_frames else None
        samples = capture_loop(
            provider,
            locator,
            args.frames,
            args.interval,
            args.interactive,
            save_dir,
            args.delay,
        )
        if len(samples) < 2:
            print(f"错误：有效帧不足 2 帧（{len(samples)}）", file=sys.stderr)
            return EXIT_NOT_ENOUGH_FRAMES
        return report_and_write(samples, output)
    finally:
        provider.close()


if __name__ == "__main__":
    sys.exit(main())
