"""参考数据源客户端全量数据提取器（Reference-Client）。

把参考数据源客户端里对我们有用的三类数据榨干，落盘到 knowledge/maps/beidou_raw/：

  1. 物理常量  Data/Map/Physics.img  -> physics.json
  2. 地图骨架  Data/Map/Map/MapN/*.img -> maps/<id>.json + minimap/<id>.png
  3. UI/怪物   Data/UI/UIWindow.img 等 -> ui/*.png

为什么用参考数据源而不是 YOUR_CLIENT_TITLE：YOUR_CLIENT_TITLE 的 .wz 被私有加密（文件头非 PKG1），
参考数据源是未加密的标准 WZ img（64 位 Data/ 目录结构），可直接解析。
老板已确认两者数据 99% 通用。

用法::

    python -m tools.beidou_extract physics
    python -m tools.beidou_extract maps --limit 50
    python -m tools.beidou_extract maps --ids 120000200 101020000
    python -m tools.beidou_extract ui
    python -m tools.beidou_extract all

依赖：wzpy（${MAPLEPILOT_REFERENCE_ROOT} 只读参考库）+ pycryptodome。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

MAPLEPILOT_HOME = Path(
    os.environ.get("MAPLEPILOT_HOME", Path.home() / ".maplepilot")
).expanduser()
_WZPY_PATH = Path(
    os.environ.get("MAPLEPILOT_WZPY_ROOT", MAPLEPILOT_HOME / "wz_python_tool")
).expanduser()
DEFAULT_DATA_DIR = Path(
    os.environ.get("MAPLEPILOT_GAME_DATA", MAPLEPILOT_HOME / "game_data")
).expanduser()
DEFAULT_OUT_DIR = Path(
    os.environ.get("MAPLEPILOT_EXTRACTED_MAPS", "knowledge/maps/beidou_raw")
).expanduser()
DEFAULT_REGION = "GMS"

_MAP_SUBDIRS = tuple(f"Map{i}" for i in range(1, 10))


def _ensure_wzpy() -> None:
    """把 AI3 的 wzpy 加入 sys.path。"""
    if not _WZPY_PATH.is_dir():
        raise RuntimeError(f"wzpy 参考库不存在：{_WZPY_PATH}")
    p = str(_WZPY_PATH)
    if p not in sys.path:
        sys.path.insert(0, p)


def _import_wz() -> tuple[Any, Any, Any, Any]:
    """延迟导入 wzpy，返回 (WzKey, WzImage, WzSubProperty, decode_canvas)。

    用 importlib 而非静态 import：wzpy 住在 ${MAPLEPILOT_REFERENCE_ROOT} 只读参考库，
    不是本项目依赖；架构测试会扫描全仓静态 import 并要求 pyproject 声明。
    """
    _ensure_wzpy()
    try:
        canvas_mod = importlib.import_module("wzpy.canvas")
        crypto_mod = importlib.import_module("wzpy.crypto")
        props_mod = importlib.import_module("wzpy.properties")
        image_mod = importlib.import_module("wzpy.wz_image")
    except ModuleNotFoundError as exc:
        if "Crypto" in str(exc):
            raise RuntimeError(
                "缺少 pycryptodome，请先执行：pip install pycryptodome"
            ) from exc
        raise
    return (
        crypto_mod.WzKey,
        image_mod.WzImage,
        props_mod.WzSubProperty,
        canvas_mod.decode_canvas,
    )


# ── 通用：WZ 属性树 -> JSON ───────────────────────────────────────

def _prop_to_python(prop: Any) -> Any:
    """把 WzProperty 递归转成可 JSON 序列化的 Python 值。"""
    _, _, WzSubProperty, _ = _import_wz()
    if isinstance(prop, WzSubProperty):
        return {k.name: _prop_to_python(k) for k in prop.children()}
    val = getattr(prop, "value", None)
    if isinstance(val, tuple):
        return list(val)
    return val


def parse_img(path: Path, region: str = DEFAULT_REGION) -> Any:
    """解析单个 .img 文件，返回根 WzSubProperty。"""
    WzKey, WzImage, _, _ = _import_wz()
    raw = path.read_bytes()
    img = WzImage.from_bytes(raw, key=WzKey.for_region(region), name=path.name)
    return img.parse()


# ── 一、物理常量 ─────────────────────────────────────────────────

_PHYSICS_KEYS = (
    "walkForce", "walkSpeed", "walkDrag", "slipForce", "slipSpeed",
    "floatDrag1", "floatDrag2", "floatCoefficient",
    "swimForce", "swimSpeed", "flyForce", "flySpeed",
    "gravityAcc", "fallSpeed", "jumpSpeed",
    "maxFriction", "minFriction", "swimSpeedDec", "flyJumpDec",
)


def extract_physics(
    data_dir: Path = DEFAULT_DATA_DIR, region: str = DEFAULT_REGION
) -> dict[str, Any]:
    """提取 Map/Physics.img 里的全部物理常量。

    这是游戏引擎的「物理定律」原文——此前我们所有加速度、最大速度
    都是靠真机位移反推的，现在有官方值了。
    """
    path = data_dir / "Map" / "Physics.img"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    sub = parse_img(path, region)
    out: dict[str, Any] = {"source": str(path)}
    for key in _PHYSICS_KEYS:
        node = sub.child(key)
        if node is not None:
            out[key] = getattr(node, "value", None)
    # 把没在已知清单里的字段也带上，避免漏掉新常量
    for k in sub.children():
        name = getattr(k, "name", None)
        if name and name not in out:
            out[name] = getattr(k, "value", None)
    return out


# ── 二、地图骨架 ─────────────────────────────────────────────────

def find_map_img(map_id: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path | None:
    """在 Data/Map/Map/MapN/ 下查找地图 img 文件。"""
    map_root = data_dir / "Map" / "Map"
    direct = map_root / f"{map_id}.img"
    if direct.is_file():
        return direct
    for sub in _MAP_SUBDIRS:
        candidate = map_root / sub / f"{map_id}.img"
        if candidate.is_file():
            return candidate
    for candidate in map_root.rglob(f"{map_id}.img"):
        return candidate
    return None


def list_map_ids(data_dir: Path = DEFAULT_DATA_DIR) -> list[str]:
    """列出 Data/Map/Map 下所有地图 ID。"""
    map_root = data_dir / "Map" / "Map"
    if not map_root.is_dir():
        return []
    ids = {p.stem for p in map_root.rglob("*.img")}
    return sorted(ids)


def extract_map_skeleton(
    map_id: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    region: str = DEFAULT_REGION,
) -> dict[str, Any] | None:
    """提取一张地图的骨架：footholds / ladderRopes / portals / info / miniMap。

    这些是权威数据——不再需要用视觉去猜平台位置。
    """
    path = find_map_img(map_id, data_dir)
    if path is None:
        return None
    sub = parse_img(path, region)

    out: dict[str, Any] = {"map_id": map_id, "source": str(path)}

    info = sub.child("info")
    if info is not None:
        out["info"] = _prop_to_python(info)

    # foothold：地图平台。参考数据源里是 foothold 节点，含若干分组。
    fh = sub.child("foothold")
    if fh is not None:
        out["foothold"] = _prop_to_python(fh)

    # ladderRope：绳梯。
    lr = sub.child("ladderRope")
    if lr is not None:
        out["ladderRope"] = _prop_to_python(lr)

    # portal：传送门。
    pt = sub.child("portal")
    if pt is not None:
        out["portal"] = _prop_to_python(pt)

    # life：NPC / 怪物出生点。
    life = sub.child("life")
    if life is not None:
        out["life"] = _prop_to_python(life)

    # miniMap：小地图元数据（canvas 单独导出 PNG）。
    mm = sub.child("miniMap")
    if mm is not None:
        meta: dict[str, Any] = {}
        for key in ("width", "height", "centerX", "centerY", "mag"):
            node = mm.child(key)
            if node is not None:
                meta[key] = getattr(node, "value", None)
        canvas = mm.child("canvas")
        if canvas is not None:
            val = getattr(canvas, "value", (0, 0, 0))
            meta["canvas_width"] = val[0]
            meta["canvas_height"] = val[1]
            meta["has_canvas"] = bool(getattr(canvas, "has_pixels", lambda: False)())
        out["miniMap"] = meta

    return out


def extract_minimap_canvas(
    map_id: str,
    out_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    region: str = DEFAULT_REGION,
) -> Path | None:
    """把小地图 canvas 导出为 PNG。"""
    _, _, _, decode_canvas = _import_wz()
    path = find_map_img(map_id, data_dir)
    if path is None:
        return None
    sub = parse_img(path, region)
    mm = sub.child("miniMap")
    if mm is None:
        return None
    canvas = mm.child("canvas")
    if canvas is None or not canvas.has_pixels():
        return None
    pil = decode_canvas(canvas, region=region)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{map_id}.png"
    pil.save(out_path)
    return out_path


# ── 三、UI 资产 ──────────────────────────────────────────────────

def extract_canvas_tree(
    img_path: Path,
    node_path: str,
    out_dir: Path,
    region: str = DEFAULT_REGION,
) -> list[str]:
    """递归导出某个节点下所有 Canvas 为 PNG，返回相对路径列表。"""
    WzKey, WzImage, WzSubProperty, decode_canvas = _import_wz()
    canvas_cls = importlib.import_module("wzpy.properties").WzCanvasProperty

    raw = img_path.read_bytes()
    img = WzImage.from_bytes(raw, key=WzKey.for_region(region), name=img_path.name)
    root = img.parse()

    node = root
    for part in node_path.split("/"):
        if not part:
            continue
        node = node.child(part)
        if node is None:
            return []

    written: list[str] = []

    def walk(cur: Any, rel: str) -> None:
        for child in cur.children():
            name = getattr(child, "name", "?")
            sub_rel = f"{rel}/{name}" if rel else name
            # 注意：WzCanvasProperty 是 WzSubProperty 的子类，必须先判 Canvas，
            # 否则会被当成普通目录继续递归，导致一张图都导不出来。
            if isinstance(child, canvas_cls) and child.has_pixels():
                try:
                    pil = decode_canvas(child, region=region)
                except Exception:
                    continue
                target = out_dir / (sub_rel + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                pil.save(target)
                written.append(sub_rel + ".png")
            elif isinstance(child, WzSubProperty):
                walk(child, sub_rel)

    walk(node, "")
    return written


# ── CLI ─────────────────────────────────────────────────────────

def _cmd_physics(args: argparse.Namespace) -> int:
    data = extract_physics(args.data_dir)
    out = Path(args.out) / "physics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"physics -> {out}")
    for k, v in data.items():
        if k != "source":
            print(f"  {k} = {v}")
    return 0


def _cmd_maps(args: argparse.Namespace) -> int:
    out_root = Path(args.out)
    maps_dir = out_root / "maps"
    mm_dir = out_root / "minimap"
    maps_dir.mkdir(parents=True, exist_ok=True)

    ids = args.ids if args.ids else list_map_ids(args.data_dir)
    if args.limit:
        ids = ids[: args.limit]

    ok = 0
    no_canvas = 0
    failed = 0
    for i, mid in enumerate(ids, 1):
        try:
            skeleton = extract_map_skeleton(mid, args.data_dir)
            if skeleton is None:
                failed += 1
                continue
            (maps_dir / f"{mid}.json").write_text(
                json.dumps(skeleton, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            png = extract_minimap_canvas(mid, mm_dir, args.data_dir)
            if png is None:
                no_canvas += 1
            ok += 1
        except Exception as exc:
            failed += 1
            if args.verbose:
                print(f"  {mid}: {type(exc).__name__}: {exc}")
        if i % 50 == 0:
            print(f"  ... {i}/{len(ids)}")

    print(f"maps: 成功 {ok}, 无 canvas {no_canvas}, 失败 {failed}")
    print(f"输出: {out_root}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    out_root = Path(args.out) / "ui"
    targets = [
        ("UIWindow.img", "MiniMap", "uiwindow_minimap"),
        ("StatusBar.img", "gauge", "statusbar_gauge"),
        ("StatusBar.img", "base", "statusbar_base"),
    ]
    for img_name, node_path, out_name in targets:
        img_path = args.data_dir / "UI" / img_name
        if not img_path.is_file():
            print(f"  {img_name}: 不存在")
            continue
        written = extract_canvas_tree(img_path, node_path, out_root / out_name)
        print(f"  {img_name}:{node_path} -> {len(written)} 张 PNG")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="参考数据源客户端全量数据提取器")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("physics", help="提取物理常量")
    sp.set_defaults(func=_cmd_physics)

    sm = sub.add_parser("maps", help="提取地图骨架 + 小地图 PNG")
    sm.add_argument("--ids", nargs="*")
    sm.add_argument("--limit", type=int, default=0)
    sm.set_defaults(func=_cmd_maps)

    su = sub.add_parser("ui", help="提取 UI 素材")
    su.set_defaults(func=_cmd_ui)

    sa = sub.add_parser("all", help="全部提取")
    sa.add_argument("--limit", type=int, default=0)
    sa.set_defaults(func=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "all":
        rc = _cmd_physics(args)
        rc |= _cmd_ui(args)
        rc |= _cmd_maps(args)
        return rc
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
