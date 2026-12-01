"""A 项目路线 JSON -> 本项目 RouteStep 结构的转换器。

A 的 JSON 实测 schema（data/legacy/王冠之地-新.json）
-----------------------------------------------------
顶层多包一层数组：`[[path, path, ...]]`（内层才是真正的 path 列表）。
文件本身**没有** BOM，但转换器仍按 `utf-8-sig` 解码，以兼容带 BOM 的同源文件。

每个 path：
    {"path_type": "platform" | "rope", "points": [point, ...]}

每个 point：
    {"position": [x, y], "action": "...", "connection": null | {...}}

- position 是 **map 坐标系**的整数坐标（不是视口像素）。
- action 实测取值：platform / jumpup / rope / combine。
- connection 实测有两种形态：
  1. `{"rope_top": [x, y]}` —— jumpup 点挂的绳子顶端（map 坐标）；
  2. `{"left": "[(x,y), ...]", "right": "[(x,y), ...]"}` —— combine 点的
     左右两侧接近路径，**值是字符串**而非数组（A 项目把它当字符串存了）。
     本转换器用 `ast.literal_eval` 安全解析，绝不 `eval`。

未知字段一律不丢弃、不猜测语义：记录到 `Route.unknown_fields` 并写 WARNING 日志。
"""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .coordinate import Coordinate

LOGGER = logging.getLogger(__name__)

# ---------- action 取值 ----------
ACTION_PLATFORM: Final[str] = "platform"
ACTION_JUMPUP: Final[str] = "jumpup"
ACTION_ROPE: Final[str] = "rope"
ACTION_COMBINE: Final[str] = "combine"

KNOWN_ACTIONS: Final[frozenset[str]] = frozenset(
    {ACTION_PLATFORM, ACTION_JUMPUP, ACTION_ROPE, ACTION_COMBINE}
)

# ---------- path_type 取值 ----------
PATH_TYPE_PLATFORM: Final[str] = "platform"
PATH_TYPE_ROPE: Final[str] = "rope"

KNOWN_PATH_TYPES: Final[frozenset[str]] = frozenset({PATH_TYPE_PLATFORM, PATH_TYPE_ROPE})

#: UTF-8 BOM。
BOM: Final[bytes] = b"\xef\xbb\xbf"

#: point 允许的字段。
POINT_FIELDS: Final[frozenset[str]] = frozenset({"position", "action", "connection"})

#: path 允许的字段。
PATH_FIELDS: Final[frozenset[str]] = frozenset({"path_type", "points"})

#: connection 允许的字段。
CONNECTION_FIELDS: Final[frozenset[str]] = frozenset({"rope_top", "left", "right"})


class RouteError(ValueError):
    """路线数据非法（结构不符、坐标非法、连接非法等）。"""


def _is_int(value: object) -> bool:
    """严格整数判定（排除 bool）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int_pair(raw: object, *, where: str) -> tuple[int, int]:
    """校验并取出 (x, y) 整数对。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise RouteError(f"{where}: 坐标必须是长度为 2 的数组，实际：{raw!r}")
    x, y = raw[0], raw[1]
    if not _is_int(x) or not _is_int(y):
        raise RouteError(f"{where}: 坐标必须是整数，实际：{raw!r}")
    return int(x), int(y)


@dataclass(frozen=True, slots=True)
class RouteStep:
    """路线中的一个路点。

    position 恒为 **map 坐标系**：A 的 JSON 记录的是整张地图的绝对坐标，
    与当前画面无关。转换器不提供任何"跳过坐标系校验"的构造路径。
    """

    position: Coordinate
    action: str
    rope_top: Coordinate | None = None
    left_approach: tuple[Coordinate, ...] = ()
    right_approach: tuple[Coordinate, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.position, Coordinate):
            raise RouteError(f"position 必须是 Coordinate，实际：{type(self.position).__name__}")
        if not self.position.is_map:
            raise RouteError(
                f"路线路点必须是 map 坐标，实际：{self.position.system}（硬约束 3）"
            )
        if not isinstance(self.action, str) or not self.action.strip():
            raise RouteError(f"action 必须是非空字符串，实际：{self.action!r}")
        for name, value in (
            ("rope_top", self.rope_top),
            ("left_approach", self.left_approach),
            ("right_approach", self.right_approach),
        ):
            if name == "rope_top":
                if value is not None and not isinstance(value, Coordinate):
                    raise RouteError("rope_top 必须是 Coordinate 或 None")
            elif not isinstance(value, tuple):
                raise RouteError(f"{name} 必须是 tuple")
            elif any(not isinstance(item, Coordinate) for item in value):
                raise RouteError(f"{name} 只能包含 Coordinate")

    @property
    def is_known_action(self) -> bool:
        """action 是否在本阶段已知的取值集合内。"""
        return self.action in KNOWN_ACTIONS

    @property
    def x(self) -> int:
        return self.position.x

    @property
    def y(self) -> int:
        return self.position.y


@dataclass(frozen=True, slots=True)
class RoutePath:
    """一条连续的路线（平台横走路径或绳子竖爬路径）。"""

    path_type: str
    steps: tuple[RouteStep, ...]
    index: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path_type, str) or self.path_type not in KNOWN_PATH_TYPES:
            raise RouteError(
                f"path_type 必须是 {sorted(KNOWN_PATH_TYPES)}，实际：{self.path_type!r}"
            )
        if not isinstance(self.steps, tuple) or not self.steps:
            raise RouteError("steps 必须是非空 tuple")

    @property
    def start(self) -> RouteStep:
        """第一个路点。"""
        return self.steps[0]

    @property
    def end(self) -> RouteStep:
        """最后一个路点。"""
        return self.steps[-1]


@dataclass(frozen=True, slots=True)
class Route:
    """一整张地图的路线集合。"""

    map_name: str
    source: str
    paths: tuple[RoutePath, ...]
    unknown_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.paths, tuple) or not self.paths:
            raise RouteError("paths 必须是非空 tuple")

    @property
    def step_count(self) -> int:
        """全部路点数量。"""
        return sum(len(path.steps) for path in self.paths)

    def all_steps(self) -> tuple[RouteStep, ...]:
        """按 path 顺序展开的全部路点。"""
        return tuple(step for path in self.paths for step in path.steps)

    def paths_of_type(self, path_type: str) -> tuple[RoutePath, ...]:
        """按 path_type 过滤。"""
        return tuple(path for path in self.paths if path.path_type == path_type)

    def unknown_actions(self) -> tuple[str, ...]:
        """本阶段不认识的 action 取值（去重排序）。"""
        return tuple(sorted({step.action for step in self.all_steps() if not step.is_known_action}))

    def bounds(self) -> tuple[int, int, int, int]:
        """地图坐标包围盒 (min_x, min_y, max_x, max_y)。"""
        steps = self.all_steps()
        xs = [step.x for step in steps]
        ys = [step.y for step in steps]
        return (min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------- 解析实现


def _parse_connection(raw: object, *, where: str, unknown: list[str]) -> dict[str, object]:
    """解析 connection 字段，返回规范化后的连接信息。

    A 的 schema 里 combine 点的 left/right 是**字符串**（如 "[(91,28),(92,28)]"），
    用 ast.literal_eval 安全解析成坐标列表；jumpup 点的 rope_top 是正常数组。
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RouteError(f"{where}: connection 必须是对象或 null，实际：{type(raw).__name__}")

    for key in raw:
        if key not in CONNECTION_FIELDS:
            unknown.append(f"{where}.connection.{key}")
            LOGGER.warning("未知 connection 字段，已记录不解释：%s.%s", where, key)

    result: dict[str, object] = {}

    if "rope_top" in raw:
        x, y = _require_int_pair(raw["rope_top"], where=f"{where}.rope_top")
        result["rope_top"] = Coordinate.map_point(x, y)

    for side in ("left", "right"):
        if side in raw:
            result[f"{side}_approach"] = _parse_approach(raw[side], where=f"{where}.{side}")

    return result


def _parse_approach(value: object, *, where: str) -> tuple[Coordinate, ...]:
    """解析 combine 点的 left/right 接近路径。

    实测该字段是字符串形式的坐标列表；也兼容已经是数组的情况。
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        try:
            # 只用 literal_eval，绝不用 eval：字符串内容来自外部文件，不可信。
            parsed: object = ast.literal_eval(text)
        except (ValueError, SyntaxError) as exc:
            raise RouteError(f"{where}: 无法解析接近路径字符串 {text[:60]!r}：{exc}") from exc
    else:
        parsed = value

    if not isinstance(parsed, (list, tuple)):
        raise RouteError(f"{where}: 接近路径必须是坐标列表，实际：{type(parsed).__name__}")

    coordinates: list[Coordinate] = []
    for index, item in enumerate(parsed):
        x, y = _require_int_pair(item, where=f"{where}[{index}]")
        coordinates.append(Coordinate.map_point(x, y))
    return tuple(coordinates)


def _parse_step(raw: object, *, where: str, unknown: list[str]) -> RouteStep:
    """解析单个路点。"""
    if not isinstance(raw, dict):
        raise RouteError(f"{where}: 路点必须是对象，实际：{type(raw).__name__}")

    for key in raw:
        if key not in POINT_FIELDS:
            unknown.append(f"{where}.{key}")
            LOGGER.warning("未知路点字段，已记录不解释：%s.%s", where, key)

    if "position" not in raw:
        raise RouteError(f"{where}: 缺少 position")
    x, y = _require_int_pair(raw["position"], where=f"{where}.position")

    action = raw.get("action")
    if not isinstance(action, str) or not action.strip():
        raise RouteError(f"{where}: action 必须是非空字符串，实际：{action!r}")
    action = action.strip().lower()
    if action not in KNOWN_ACTIONS:
        LOGGER.warning("未知 action %r（%s），按原样保留", action, where)

    connection = _parse_connection(raw.get("connection"), where=where, unknown=unknown)

    rope_top = connection.get("rope_top")
    left = connection.get("left_approach")
    right = connection.get("right_approach")

    return RouteStep(
        position=Coordinate.map_point(x, y),
        action=action,
        rope_top=rope_top if isinstance(rope_top, Coordinate) else None,
        left_approach=left if isinstance(left, tuple) else (),
        right_approach=right if isinstance(right, tuple) else (),
    )


def _parse_path(raw: object, *, index: int, unknown: list[str]) -> RoutePath:
    """解析单条路线。"""
    where = f"paths[{index}]"
    if not isinstance(raw, dict):
        raise RouteError(f"{where}: 路线必须是对象，实际：{type(raw).__name__}")

    for key in raw:
        if key not in PATH_FIELDS:
            unknown.append(f"{where}.{key}")
            LOGGER.warning("未知路线字段，已记录不解释：%s.%s", where, key)

    path_type = raw.get("path_type")
    if not isinstance(path_type, str) or not path_type.strip():
        raise RouteError(f"{where}: path_type 必须是非空字符串，实际：{path_type!r}")
    path_type = path_type.strip().lower()

    points = raw.get("points")
    if not isinstance(points, (list, tuple)) or not points:
        raise RouteError(f"{where}: points 必须是非空数组")

    steps = tuple(
        _parse_step(point, where=f"{where}.points[{i}]", unknown=unknown)
        for i, point in enumerate(points)
    )
    return RoutePath(path_type=path_type, steps=steps, index=index)


def _unwrap_top_level(data: object) -> list[object]:
    """去掉 A 项目多包的那一层数组。

    实测顶层是 [[path, ...]]（长度为 1 的外层数组）。这里做通用处理：
    若顶层是"只含一个列表的列表"，就下钻一层；否则原样当作 path 列表。
    """
    if not isinstance(data, list):
        raise RouteError(f"路线文件顶层必须是数组，实际：{type(data).__name__}")
    if not data:
        raise RouteError("路线文件顶层数组为空")
    if len(data) == 1 and isinstance(data[0], list):
        return list(data[0])
    return list(data)


def load_route(path: str | Path, *, map_name: str | None = None) -> Route:
    """读取并解析 A 项目的路线 JSON。

    参数
    ----
    path:
        路线文件路径。
    map_name:
        地图名；留空时用文件名（去扩展名）。

    异常
    ----
    RouteError: 文件不存在、JSON 非法、结构不符或坐标非法。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise RouteError(f"路线文件不存在：{file_path}")

    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        raise RouteError(f"路线文件为空：{file_path}")

    # utf-8-sig 会吞掉可选的 BOM；实测该文件无 BOM，但同源文件可能有。
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RouteError(f"路线文件不是合法 UTF-8：{file_path}：{exc}") from exc

    try:
        data: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RouteError(f"路线文件不是合法 JSON：{file_path}：{exc}") from exc

    return parse_route(
        data,
        source=str(file_path),
        map_name=map_name if map_name is not None else file_path.stem,
    )


def parse_route(data: object, *, source: str = "<memory>", map_name: str = "unknown") -> Route:
    """从已解析的 JSON 数据构造 Route（便于测试直接喂字典）。"""
    unknown: list[str] = []
    paths_raw = _unwrap_top_level(data)
    paths = tuple(
        _parse_path(raw, index=index, unknown=unknown) for index, raw in enumerate(paths_raw)
    )
    if not paths:
        raise RouteError("路线文件不含任何路线")

    route = Route(
        map_name=map_name,
        source=source,
        paths=paths,
        unknown_fields=tuple(sorted(set(unknown))),
    )
    LOGGER.info(
        "路线已解析：map=%s paths=%d steps=%d unknown_fields=%d",
        route.map_name,
        len(route.paths),
        route.step_count,
        len(route.unknown_fields),
    )
    return route
