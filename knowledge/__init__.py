"""MaplePilot knowledge 包：权威游戏数据（物理常量 + 地图骨架）。

职责
----
存放**从游戏客户端解包出来的权威数据**，供其他包读取。
本包不做业务决策、不按键、不做视觉识别。

数据来源
--------
YOUR_CLIENT_TITLE 的 `.wz` 被私有加密无法读取；参考数据源客户端 `Reference-Client`
的 `Data/` 是未加密的标准 WZ img，由 `tools/beidou_extract.py` 全量导出。

实测（2026-11-29）：参考数据源与 QQ `maps_json` 的 1110 段平台逐个 id、
逐个坐标字段比对，**0 处不同**；坐标系无需任何 Y 轴翻转。

公开接口
--------
- `physics`：游戏引擎物理常量（19 个官方值）+ `CHARACTER_MASS` 换算

数据资产（非代码）
------------------
- `knowledge/maps/beidou_raw/physics.json`：物理常量原文
- `knowledge/maps/beidou_raw/index.json`：5364 张地图的骨架摘要
- `knowledge/maps/beidou_raw/maps/`：单图完整骨架（gitignore，可重新生成）
- `knowledge/maps/beidou_raw/minimap/`：小地图 canvas PNG（gitignore）
- `knowledge/maps/beidou_raw/ui/`：UI 素材（gitignore）

硬约束
------
本包只读：不写文件、不修改数据、不做推断性补全。
"""

from .physics import (
    CHARACTER_MASS,
    DEFAULT_PHYSICS_PATH,
    GamePhysics,
    load_physics,
)

__all__: list[str] = [
    "CHARACTER_MASS",
    "DEFAULT_PHYSICS_PATH",
    "GamePhysics",
    "load_physics",
]