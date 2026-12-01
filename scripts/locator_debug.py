"""定位器调试图渲染：把候选框画到截图上，供 --debug-locator 复盘。

为什么放在 scripts/ 而不是 perception/
=====================================
perception 包的职责是"输出位置 + confidence + source"，不负责写文件、
更不负责给人看调试图。渲染调试图是**运维/诊断**行为，属于脚本层。
另外用标准库手写 PNG 编码（与 run_route_probe.py 一致），不引入图像库依赖。

图上画什么
==========
- 被淘汰的候选：按淘汰原因着色的细框；
- 通过的候选：绿色粗框；
- 最终选中的矩形：黄色粗框 + 中心十字。

颜色刻意用纯色而非半透明填充：真实截图本身就是花花绿绿的，填充会盖住边框本身，
反而看不出"这条边到底有没有线"。
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Final

import numpy as np

from perception.self_locator import LocatorDiagnosis

PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"
PNG_FILTER_NONE: Final[bytes] = b"\x00"

#: 淘汰原因关键词 -> 边框颜色（BGR）。按顺序匹配，先命中先用。
REASON_COLORS: Final[tuple[tuple[str, tuple[int, int, int]], ...]] = (
    ("第三条边能量比", (255, 0, 255)),
    ("第三条边能量", (0, 165, 255)),
    ("三条最好边均匀度", (255, 128, 0)),
    ("三条最好边灰度差", (0, 128, 255)),
    ("长宽比", (128, 0, 128)),
    ("置信度", (0, 255, 255)),
    ("退化", (128, 128, 128)),
)
#: 通过校验的候选颜色（绿）。
PASS_COLOR: Final[tuple[int, int, int]] = (0, 220, 0)
#: 最终选中矩形的颜色（黄）。
SELECTED_COLOR: Final[tuple[int, int, int]] = (0, 255, 255)
#: 淘汰候选的框线宽度。
REJECT_THICKNESS: Final[int] = 1
#: 通过候选的框线宽度。
PASS_THICKNESS: Final[int] = 2
#: 选中矩形的框线宽度。
SELECTED_THICKNESS: Final[int] = 3


def color_for_reason(reason: str) -> tuple[int, int, int]:
    """按淘汰原因选颜色（未知原因用白色）。"""
    for keyword, color in REASON_COLORS:
        if keyword in reason:
            return color
    return (255, 255, 255)


def draw_rect(
    canvas: np.ndarray,
    left: int,
    top: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """在 BGR 画布上画空心矩形（越界自动裁剪，绝不抛异常）。"""
    canvas_height, canvas_width = int(canvas.shape[0]), int(canvas.shape[1])
    x0 = max(0, min(canvas_width - 1, int(left)))
    y0 = max(0, min(canvas_height - 1, int(top)))
    x1 = max(0, min(canvas_width - 1, int(left + width - 1)))
    y1 = max(0, min(canvas_height - 1, int(top + height - 1)))
    if x1 <= x0 or y1 <= y0:
        return
    for offset in range(max(1, int(thickness))):
        y_lo, y_hi = y0 + offset, y1 - offset
        x_lo, x_hi = x0 + offset, x1 - offset
        if y_hi < y_lo or x_hi < x_lo:
            break
        canvas[y_lo, x_lo : x_hi + 1] = color
        canvas[y_hi, x_lo : x_hi + 1] = color
        canvas[y_lo : y_hi + 1, x_lo] = color
        canvas[y_lo : y_hi + 1, x_hi] = color


def draw_cross(
    canvas: np.ndarray,
    center_x: int,
    center_y: int,
    color: tuple[int, int, int],
    arm: int = 6,
) -> None:
    """在指定位置画一个十字（标出最终选中的中心）。"""
    canvas_height, canvas_width = int(canvas.shape[0]), int(canvas.shape[1])
    y_lo = max(0, center_y - arm)
    y_hi = min(canvas_height, center_y + arm + 1)
    x_lo = max(0, center_x - arm)
    x_hi = min(canvas_width, center_x + arm + 1)
    if 0 <= center_y < canvas_height:
        canvas[center_y, x_lo:x_hi] = color
    if 0 <= center_x < canvas_width:
        canvas[y_lo:y_hi, center_x] = color


def render_candidates(frame_bgr: np.ndarray, diagnosis: LocatorDiagnosis) -> np.ndarray:
    """把候选框画到帧的副本上，返回新画布（不修改原帧）。"""
    canvas = np.array(frame_bgr, dtype=np.uint8, copy=True)
    for item in diagnosis.candidates:
        if item.accepted:
            continue
        roi = item.roi
        draw_rect(
            canvas,
            roi.left,
            roi.top,
            roi.width,
            roi.height,
            color_for_reason(item.reason),
            REJECT_THICKNESS,
        )
    for item in diagnosis.candidates:
        if not item.accepted:
            continue
        roi = item.roi
        draw_rect(
            canvas,
            roi.left,
            roi.top,
            roi.width,
            roi.height,
            PASS_COLOR,
            PASS_THICKNESS,
        )
    selected = diagnosis.selected
    if selected is not None:
        draw_rect(
            canvas,
            selected.left,
            selected.top,
            selected.width,
            selected.height,
            SELECTED_COLOR,
            SELECTED_THICKNESS,
        )
        draw_cross(
            canvas,
            selected.left + selected.width // 2,
            selected.top + selected.height // 2,
            SELECTED_COLOR,
        )
    return canvas


def write_png(path: Path, array: np.ndarray) -> None:
    """用标准库写 PNG（不引入图像库）。"""
    height, width = int(array.shape[0]), int(array.shape[1])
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


def format_candidate_table(diagnosis: LocatorDiagnosis, limit: int = 20) -> str:
    """把候选列表格式化成等宽文本表（终端直接可读）。"""
    if not diagnosis.candidates:
        return "（没有任何候选）"
    header = (
        "  #  矩形 (x,y,w,h)          来源                    conf  "
        "四条边能量                        判定"
    )
    lines = [header, "-" * len(header)]
    for index, item in enumerate(diagnosis.candidates[:limit], 1):
        roi = item.roi
        rect = f"({roi.left},{roi.top},{roi.width}x{roi.height})"
        if item.metrics is None:
            energies = "-"
        else:
            energies = "/".join(f"{value:.0f}" for value in item.metrics.side_energies)
        verdict = "PASS" if item.accepted else f"REJECT {item.reason}"
        lines.append(
            f"{index:>3}  {rect:<22} {roi.source:<22} {item.confidence:>6.3f}  "
            f"{energies:<34} {verdict}"
        )
    if len(diagnosis.candidates) > limit:
        lines.append(f"... 另有 {len(diagnosis.candidates) - limit} 个候选未列出")
    return "\n".join(lines)


def format_diagnosis_report(diagnosis: LocatorDiagnosis) -> str:
    """生成完整的诊断报告（终端打印用）。"""
    height, width = diagnosis.frame_shape
    lines = [
        f"帧尺寸：{width}x{height}",
        f"候选来源：{diagnosis.candidate_counts}",
        f"候选总数：{len(diagnosis.candidates)}，通过校验：{diagnosis.passed_count}",
    ]
    if diagnosis.note:
        lines.append(f"说明：{diagnosis.note}")
    histogram = diagnosis.reason_histogram()
    if histogram:
        lines.append("")
        lines.append("淘汰原因统计（按数量降序）：")
        for reason, count in histogram.items():
            lines.append(f"  {count:>3} 个  {reason}")
    lines.append("")
    lines.append("候选明细（按 rank 降序）：")
    lines.append(format_candidate_table(diagnosis))
    lines.append("")
    selected = diagnosis.selected
    if selected is None:
        lines.append("结论：没有任何候选通过校验 -> 定位失败。")
    else:
        lines.append(
            f"结论：选中 ({selected.left},{selected.top},{selected.width}x"
            f"{selected.height}) conf={selected.confidence:.3f} source={selected.source}"
        )
    return "\n".join(lines)


def save_debug_artifacts(
    directory: Path,
    frame_bgr: np.ndarray,
    diagnosis: LocatorDiagnosis,
    *,
    stem: str = "locator",
) -> dict[str, Path]:
    """把原始截图、候选框图、诊断报告全部落盘，返回 {种类: 路径}。"""
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / f"{stem}_frame.png"
    overlay_path = directory / f"{stem}_candidates.png"
    report_path = directory / f"{stem}_report.txt"
    write_png(raw_path, np.ascontiguousarray(frame_bgr, dtype=np.uint8))
    write_png(
        overlay_path,
        np.ascontiguousarray(render_candidates(frame_bgr, diagnosis), dtype=np.uint8),
    )
    report_path.write_text(format_diagnosis_report(diagnosis), encoding="utf-8")
    return {"frame": raw_path, "candidates": overlay_path, "report": report_path}
