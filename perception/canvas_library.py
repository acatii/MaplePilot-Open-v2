"""小地图 canvas 模板库：按地图 ID 索引参考数据源导出的官方小地图图片。

为什么需要它
------------
旧方案靠"白框检测"猜小地图位置：枚举所有行组×列组的组合，慢且脆，
遇到白色天空、白色 UI 线条就误判。

参考数据源解包给了 2213 张**官方小地图 canvas**（每张地图一张，尺寸各异）。
有了它就能反过来做：**先认出这是哪张地图，再把 canvas 模板匹配到画面上**，
一次 `cv2.matchTemplate` 就得到精确位置，不需要任何猜测。

目录约定
--------
::

    knowledge/maps/beidou_raw/
      index.json          # 5364 张地图的摘要（含 canvas 尺寸）
      minimap/<mapId>.png # 2213 张 canvas

实测（2026-11-29）
------------------
- 5364 张地图中 2213 张有 canvas（41.3%），其余是空占位图（.img 仅 387 字节）；
- canvas 尺寸从 70x276 到 383x49，长宽比 0.254 ~ 7.816，跨度 30.8 倍；
- **尺寸是动态的**，所以不能用固定尺寸模板，必须按地图 ID 查表。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from perception.image_io import ImageIoError, decode_png_rgba

LOGGER = logging.getLogger(__name__)

#: 参考数据源提取产物默认根目录。
DEFAULT_CANVAS_ROOT: Final[Path] = Path("knowledge/maps/beidou_raw")


class CanvasLibraryError(RuntimeError):
    """canvas 模板库异常（目录缺失、索引损坏等）。"""


@dataclass(frozen=True, slots=True)
class CanvasEntry:
    """一张小地图 canvas 的元数据。"""

    map_id: int
    path: Path
    width: int
    height: int
    world_width: int
    world_height: int
    center_x: int
    center_y: int
    magnification: int

    @property
    def size(self) -> tuple[int, int]:
        """(宽, 高)。"""
        return (self.width, self.height)

    @property
    def scale(self) -> float:
        """世界 px / canvas px = `2 ** magnification`。"""
        return float(2 ** self.magnification)


class CanvasLibrary:
    """按地图 ID 索引的 canvas 模板库。

    用法::

        lib = CanvasLibrary()
        if lib.has(103000000):
            entry = lib.entry(103000000)
            image = lib.load(103000000)

    设计要点
    --------
    - **懒加载**：构造时只读 `index.json`（1 MB），不加载 2213 张 PNG；
    - **不缓存图像**：调用方决定缓存策略，避免 2213 张图撑爆内存；
    - **索引缺失时降级**：没有 index.json 就扫描 minimap/ 目录重建。
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(DEFAULT_CANVAS_ROOT if root is None else root)
        self._entries: dict[int, CanvasEntry] = {}
        self._loaded = False

    @property
    def root(self) -> Path:
        """canvas 根目录。"""
        return self._root

    @property
    def minimap_dir(self) -> Path:
        """canvas PNG 目录。"""
        return self._root / "minimap"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        index_path = self._root / "index.json"
        if index_path.is_file():
            self._load_from_index(index_path)
        else:
            LOGGER.warning("缺少 index.json，回退为扫描目录：%s", index_path)
            self._scan_dir()

    def _load_from_index(self, index_path: Path) -> None:
        try:
            raw: dict[str, Any] = json.loads(
                index_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise CanvasLibraryError(f"读取索引失败：{index_path}：{exc}") from exc

        for map_id_text, meta in raw.items():
            if not isinstance(meta, dict):
                continue
            canvas_w = meta.get("canvas_w")
            canvas_h = meta.get("canvas_h")
            if not canvas_w or not canvas_h:
                continue
            try:
                map_id = int(map_id_text)
            except ValueError:
                continue
            path = self.minimap_dir / f"{map_id}.png"
            if not path.is_file():
                continue
            self._entries[map_id] = CanvasEntry(
                map_id=map_id,
                path=path,
                width=int(canvas_w),
                height=int(canvas_h),
                world_width=int(meta.get("world_w") or 0),
                world_height=int(meta.get("world_h") or 0),
                center_x=int(meta.get("center_x") or 0),
                center_y=int(meta.get("center_y") or 0),
                magnification=int(meta.get("mag") or 4),
            )
        LOGGER.info("canvas 模板库就绪：%d 张（来自索引）", len(self._entries))

    def _scan_dir(self) -> None:
        if not self.minimap_dir.is_dir():
            raise CanvasLibraryError(f"canvas 目录不存在：{self.minimap_dir}")
        for path in sorted(self.minimap_dir.glob("*.png")):
            try:
                map_id = int(path.stem)
            except ValueError:
                continue
            self._entries[map_id] = CanvasEntry(
                map_id=map_id,
                path=path,
                width=0,
                height=0,
                world_width=0,
                world_height=0,
                center_x=0,
                center_y=0,
                magnification=4,
            )
        LOGGER.info("canvas 模板库就绪：%d 张（扫描目录）", len(self._entries))

    @property
    def count(self) -> int:
        """库里的 canvas 数量。"""
        self._ensure_loaded()
        return len(self._entries)

    def has(self, map_id: int) -> bool:
        """该地图是否有 canvas 模板。"""
        self._ensure_loaded()
        return map_id in self._entries

    def entry(self, map_id: int) -> CanvasEntry:
        """取元数据；不存在抛 KeyError。"""
        self._ensure_loaded()
        if map_id not in self._entries:
            raise KeyError(f"地图 {map_id} 没有 canvas 模板")
        return self._entries[map_id]

    def map_ids(self) -> tuple[int, ...]:
        """所有有 canvas 的地图 ID。"""
        self._ensure_loaded()
        return tuple(sorted(self._entries))

    def load(self, map_id: int) -> np.ndarray:
        """加载 canvas 图像（BGR 或 BGRA）。"""
        entry = self.entry(map_id)
        try:
            raw = entry.path.read_bytes()
        except OSError as exc:
            raise CanvasLibraryError(
                f"读取 canvas 失败：{entry.path}：{exc}"
            ) from exc
        # 注意：必须保留 alpha 通道。
        # 项目自带的 image_io.load_image 会主动丢弃 alpha（见其源码注释），
        # 而 canvas 的透明区域是**关键信息**——小地图在游戏里是叠加在
        # 场景上的，透明部分显示的是背后的游戏画面，匹配时必须屏蔽掉。
        # 实测 101000000 的 canvas 有 66.1% 像素完全透明。
        try:
            return decode_png_rgba(raw)
        except ImageIoError as exc:
            raise CanvasLibraryError(
                f"canvas 解码失败：{entry.path}：{exc}"
            ) from exc
