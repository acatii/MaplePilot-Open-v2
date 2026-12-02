"""《边玩边录地图生成器》：按 F9 跑一圈，自动产出归一化平台/绳索数据。

用法
====
    .venv\\Scripts\\python.exe -X utf8 tools\\map_recorder.py --provider my_locator:global_point

- **F9** 开始录制，再按 **F9** 结束并导出（刻意避开 F12 急停键）；
- 玩家手动跑图一圈即可，工具只记录，不接管任何输入。

三条硬规矩（V4 任务书）
======================
1. **录制中只存原始全局像素坐标**，结束时才统一减 ``(min_x, min_y)``
   再除以全景图 ``(total_w, total_h)``。边录边归一化必越界——全景图在变大。
2. 只有「**持续水平移动且纵轴波动 ≤ 2px**」的轨迹才聚合成平台，
   跳跃轨迹绝不会被录成"空中平台"。
3. JSON / PNG **默认写到 ``MAPLEPILOT_HOME`` 指定的外部目录**，
   并拒绝任何落在仓库内的输出路径（防泄密）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOGGER = logging.getLogger(__name__)

#: 聚合平台时允许的单步纵轴波动（像素）。
MAX_VERTICAL_JITTER_PX: Final[float] = 2.0
#: 判定为"水平移动"所需的最小单步横向位移（像素）。
MIN_HORIZONTAL_STEP_PX: Final[float] = 1.0
#: 录制轮询间隔（秒）。
POLL_INTERVAL_SECONDS: Final[float] = 0.05


class MapRecorderError(RuntimeError):
    """录制或导出失败。"""


def default_output_dir() -> Path:
    """默认输出目录：``MAPLEPILOT_HOME/maps``。未配置环境变量直接报错。"""
    root = os.environ.get("MAPLEPILOT_HOME", "").strip()
    if not root:
        raise MapRecorderError(
            "未设置 MAPLEPILOT_HOME。录图产物必须写到仓库外的数据目录，严禁落进 Git 仓库"
        )
    return Path(root) / "maps"


def ensure_external(path: Path) -> Path:
    """拒绝仓库内的输出路径（防泄密），返回解析后的绝对路径。"""
    resolved = Path(path).expanduser().resolve()
    repo = ROOT.resolve()
    if resolved == repo or repo in resolved.parents:
        raise MapRecorderError(f"输出目录必须位于仓库之外：{resolved}")
    return resolved


class MapRecorder:
    """边玩边录：记录原始全局像素轨迹，结束时统一归一化。"""

    def __init__(
        self,
        *,
        output_dir: str | Path | None = None,
        max_vertical_jitter_px: float = MAX_VERTICAL_JITTER_PX,
        min_horizontal_step_px: float = MIN_HORIZONTAL_STEP_PX,
    ) -> None:
        if max_vertical_jitter_px < 0 or min_horizontal_step_px < 0:
            raise ValueError("抖动/步长阈值不能为负")
        self._jitter = float(max_vertical_jitter_px)
        self._min_step = float(min_horizontal_step_px)
        self._output_dir = ensure_external(
            default_output_dir() if output_dir is None else Path(output_dir)
        )
        self._recording = False
        self._points: list[tuple[float, float]] = []
        self._ropes: list[tuple[float, float]] = []

    @property
    def recording(self) -> bool:
        """当前是否正在录制。"""
        return self._recording

    @property
    def output_dir(self) -> Path:
        """产物输出目录（已校验在仓库外）。"""
        return self._output_dir

    @property
    def points(self) -> tuple[tuple[float, float], ...]:
        """已记录的原始轨迹点。"""
        return tuple(self._points)

    def toggle(self) -> bool:
        """F9 边沿触发：开始/结束切换，返回切换后的录制状态。"""
        self._recording = not self._recording
        LOGGER.info(
            "录制%s，已记录 %d 点", "开始" if self._recording else "结束", len(self._points)
        )
        return self._recording

    def record(self, x: float, y: float) -> None:
        """记录一个**原始全局像素**坐标（录制中才生效）。"""
        if self._recording:
            self._points.append((float(x), float(y)))

    def mark_rope(self, x: float, y: float) -> None:
        """标记一个绳索点（原始像素坐标）。"""
        if self._recording:
            self._ropes.append((float(x), float(y)))

    # ── 平台聚合 ─────────────────────────────────────────────
    def _extract_platforms(
        self, points: list[tuple[float, float]]
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """把「持续水平移动且 Δy≤2px」的连续片段聚成平台，其余丢弃。"""
        platforms: list[tuple[tuple[float, float], tuple[float, float]]] = []
        if len(points) < 2:
            return platforms
        start = last = points[0]
        direction = 0
        travelled = 0.0
        for current in points[1:]:
            dx = current[0] - last[0]
            dy = current[1] - last[1]
            sign = 1 if dx > 0 else (-1 if dx < 0 else 0)
            horizontal = abs(dx) >= self._min_step and abs(dy) <= self._jitter
            if horizontal and (direction == 0 or sign == direction):
                direction = sign
                travelled += abs(dx)
                last = current
                continue
            if travelled > 0.0:
                platforms.append((start, last))
            start = last = current
            direction = 0
            travelled = 0.0
        if travelled > 0.0:
            platforms.append((start, last))
        return platforms

    # ── 结束归一化 ───────────────────────────────────────────
    def finish(self) -> dict:
        """结束录制并统一归一化，返回可序列化的地图数据。

        **归一化只在这里做一次**：先取全程边界，再减 min、除以总宽高，
        输出严格落在 [0.0, 1.0]。
        """
        samples = self._points + self._ropes
        if not samples:
            raise MapRecorderError("没有记录到任何轨迹，无法导出")
        xs = [p[0] for p in samples]
        ys = [p[1] for p in samples]
        min_x, min_y = min(xs), min(ys)
        total_w = max(max(xs) - min_x, 0.0)
        total_h = max(max(ys) - min_y, 0.0)

        def norm(point: tuple[float, float]) -> tuple[float, float]:
            nx = (point[0] - min_x) / total_w if total_w > 0 else 0.0
            ny = (point[1] - min_y) / total_h if total_h > 0 else 0.0
            return (min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0))

        platforms = [
            {"x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1]}
            for a, b in ((norm(p), norm(q)) for p, q in self._extract_platforms(self._points))
        ]
        return {
            "version": 1,
            "coordinate_system": "normalized_0_1",
            "raw_bounds": {
                "min_x": min_x,
                "min_y": min_y,
                "total_w": total_w,
                "total_h": total_h,
            },
            "platforms": platforms,
            "ropes": [{"x": norm(p)[0], "y": norm(p)[1]} for p in self._ropes],
            "trajectory": [{"x": norm(p)[0], "y": norm(p)[1]} for p in self._points],
        }

    # ── 导出 ─────────────────────────────────────────────────
    def save(self, name: str = "map_recording") -> tuple[Path, Path]:
        """导出 JSON + PNG 到外部目录，返回两个文件路径。"""
        data = self.finish()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self._output_dir / f"{name}.json"
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        png_path = self._output_dir / f"{name}.png"
        self._render_png(data, png_path)
        LOGGER.info("录图产物：%s / %s", json_path, png_path)
        return json_path, png_path

    @staticmethod
    def _render_png(data: dict, path: Path, size: tuple[int, int] = (800, 600)) -> None:
        """把归一化结果画成预览 PNG（白底、绿平台、蓝绳索、灰轨迹）。"""
        import cv2
        import numpy as np

        width, height = size
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        def pixel(x: float, y: float) -> tuple[int, int]:
            return (int(round(x * (width - 1))), int(round(y * (height - 1))))

        for segment in data["platforms"]:
            cv2.line(
                canvas,
                pixel(segment["x1"], segment["y1"]),
                pixel(segment["x2"], segment["y2"]),
                (0, 160, 0),
                2,
            )
        for rope in data["ropes"]:
            cv2.circle(canvas, pixel(rope["x"], rope["y"]), 4, (200, 80, 0), -1)
        trajectory = [pixel(p["x"], p["y"]) for p in data["trajectory"]]
        for a, b in zip(trajectory, trajectory[1:], strict=False):
            cv2.line(canvas, a, b, (170, 170, 170), 1)
        ok, buffer = cv2.imencode(".png", canvas)
        if not ok:
            raise MapRecorderError(f"PNG 编码失败：{path}")
        path.write_bytes(buffer.tobytes())


def _load_provider(spec: str):
    """载入 ``module:function`` 形式的全局像素坐标来源。

    工具只负责记录与归一化，**不接管输入、不内置定位**；
    坐标由既有定位链路注入，避免在这里再造一套截图/定位逻辑。
    """
    import importlib

    module_name, sep, func_name = spec.partition(":")
    if not sep or not module_name or not func_name:
        raise MapRecorderError(f"--provider 必须是 module:function 形式：{spec!r}")
    provider = getattr(importlib.import_module(module_name), func_name, None)
    if not callable(provider):
        raise MapRecorderError(f"--provider 指向的对象不可调用：{spec!r}")
    return provider


def main(argv: list[str] | None = None) -> int:
    """命令行入口：F9 开始/结束录制，结束自动导出。"""
    parser = argparse.ArgumentParser(description="边玩边录地图生成器（F9 开始/结束）")
    parser.add_argument("--output-dir", default=None, help="输出目录，默认 MAPLEPILOT_HOME/maps")
    parser.add_argument("--name", default="map_recording", help="产物文件名（不含扩展名）")
    parser.add_argument(
        "--provider",
        required=True,
        help=(
            "全局像素坐标来源，格式 module:function。"
            "函数每次调用返回 (x, y) 或 None；由定位链路提供，本工具不接管输入"
        ),
    )
    args = parser.parse_args(argv)

    from input.guards import f9_pressed  # noqa: PLC0415 - 仅 CLI 需要真实热键

    recorder = MapRecorder(output_dir=args.output_dir)
    provider = _load_provider(args.provider)
    print("按 F9 开始录制，跑完一圈再按 F9 结束并导出。Ctrl+C 放弃。")
    was_pressed = False
    try:
        while True:
            pressed = f9_pressed()
            if pressed and not was_pressed and recorder.toggle() is False:
                json_path, png_path = recorder.save(args.name)
                print(f"已导出：{json_path}\n        {png_path}")
                return 0
            was_pressed = pressed
            if recorder.recording:
                point = provider()
                if point is not None:
                    recorder.record(float(point[0]), float(point[1]))
            time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("已放弃录制。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
