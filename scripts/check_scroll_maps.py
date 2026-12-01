"""查两张目标地图的 ID 与尺寸（供总监判断）。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

_HOME = Path(os.environ.get("MAPLEPILOT_HOME", Path.home() / ".maplepilot")).expanduser()
BASE = Path(os.environ.get("MAPLEPILOT_MAPS_DIR", _HOME / "maps_json")).expanduser()
TARGETS = [
    "120000100", "120000200", "120000300",
    "101000100", "101000101", "101020000", "101020002",
]


def main() -> None:
    header = (
        f'{"mapId":>10} {"world W x H":>14} {"mag":>3} '
        f'{"canvas W x H":>14} {"ratio":>7} {"canvas":>7}'
    )
    print(header)
    print("-" * len(header))
    for token in TARGETS:
        path = BASE / f"{token}.json"
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        mm = raw.get("miniMap") or {}
        width, height, mag = mm.get("width"), mm.get("height"), mm.get("magnification")
        if not width or not height:
            continue
        scale = 2 ** int(mag)
        cw = int(math.floor(width / scale + 0.5))
        ch = int(math.floor(height / scale + 0.5))
        has_canvas = "yes" if mm.get("canvas") else "no"
        ratio = width / height
        print(
            f"{token:>10} {width:>6}x{height:<6} {mag:>3} "
            f"{cw:>6}x{ch:<6} {ratio:>7.2f} {has_canvas:>7}"
        )


if __name__ == "__main__":
    main()
