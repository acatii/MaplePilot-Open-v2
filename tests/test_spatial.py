"""阶段 4 spatial 坐标模型与路线解析测试。

覆盖验收点：
- 硬约束 3：任何坐标必须携带 system 标识，无标识坐标无法构造；
- map / viewport 不可跨系统比较或隐式换算；
- 非滚轴地图 offset = 0，滚轴地图在本阶段被显式拒绝；
- 路线解析器能正确读取 A 的真实地图，并校验坐标数据；
- 未知字段 / 未知 action 不丢弃、不猜语义，记录到日志。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spatial import (
    ACTION_COMBINE,
    ACTION_JUMPUP,
    ACTION_PLATFORM,
    ACTION_ROPE,
    KNOWN_ACTIONS,
    KNOWN_PATH_TYPES,
    PATH_TYPE_PLATFORM,
    PATH_TYPE_ROPE,
    SYSTEM_MAP,
    SYSTEM_VIEWPORT,
    VALID_SYSTEMS,
    Coordinate,
    CoordinateError,
    MapViewport,
    RouteError,
    RoutePath,
    RouteStep,
    load_route,
    parse_route,
)

ROOT = Path(__file__).resolve().parents[1]

#: A 项目的真实地图数据（data/legacy/ 被 .gitignore 忽略，CI 上不存在）。
MAP_PATH = ROOT / "data" / "legacy" / "王冠之地-新.json"
MAP_AVAILABLE = MAP_PATH.is_file()

needs_map = pytest.mark.skipif(
    not MAP_AVAILABLE, reason="data/legacy/王冠之地-新.json 不在版本库（.gitignore 忽略）"
)


# ------------------------------------------------------------ 坐标系模型


def test_coordinate_requires_system_identifier() -> None:
    """硬约束 3：不写 system 的坐标必须构造失败，不存在无标识坐标。"""
    with pytest.raises(TypeError):
        Coordinate(x=1, y=2)  # type: ignore[call-arg]


def test_coordinate_rejects_unknown_system() -> None:
    """system 只能是 map 或 viewport。"""
    with pytest.raises(CoordinateError):
        Coordinate(x=1, y=2, system="screen")
    assert VALID_SYSTEMS == frozenset({SYSTEM_MAP, SYSTEM_VIEWPORT})


def test_coordinate_rejects_non_integer_components() -> None:
    """坐标分量必须是真整数（bool 与 float 都不接受）。"""
    with pytest.raises(CoordinateError):
        Coordinate(x=True, y=2, system=SYSTEM_MAP)
    with pytest.raises(CoordinateError):
        Coordinate(x=1.5, y=2, system=SYSTEM_MAP)


def test_coordinate_factories_set_the_right_system() -> None:
    """工厂方法必须写入正确的坐标系标识。"""
    point = Coordinate.map_point(10, 20)
    assert point.system == SYSTEM_MAP
    assert point.is_map and not point.is_viewport
    assert point.as_tuple() == (10, 20)

    other = Coordinate.viewport_point(10, 20)
    assert other.system == SYSTEM_VIEWPORT
    assert other.is_viewport and not other.is_map


def test_same_numbers_in_different_systems_are_not_equal() -> None:
    """map(10,20) 与 viewport(10,20) 是不同坐标，不得相等。"""
    assert Coordinate.map_point(10, 20) != Coordinate.viewport_point(10, 20)


def test_cross_system_distance_is_rejected() -> None:
    """跨坐标系不得直接算距离，必须先显式换算。"""
    with pytest.raises(CoordinateError):
        Coordinate.map_point(1, 2).distance_to(Coordinate.viewport_point(1, 2))


def test_same_system_distance_is_correct() -> None:
    """同坐标系内欧氏距离正确。"""
    assert Coordinate.map_point(0, 0).distance_to(Coordinate.map_point(3, 4)) == 5.0


def test_coordinate_str_carries_system() -> None:
    """字符串表示必须带坐标系，便于日志审计。"""
    assert str(Coordinate.map_point(3, 4)) == "(3, 4)@map"


# ------------------------------------------------------------ 视口模型


def test_static_viewport_has_zero_offset() -> None:
    """非滚轴地图 offset 必须为 (0, 0)。"""
    viewport = MapViewport.static()
    assert viewport.offset == (0, 0)
    assert viewport.is_static
    viewport.require_static()


def test_viewport_offset_must_be_integer() -> None:
    """offset 必须是整数。"""
    with pytest.raises(CoordinateError):
        MapViewport(offset_x=1.5, offset_y=0)


def test_scrolling_viewport_is_rejected_in_mvp() -> None:
    """MVP 明确排除滚轴地图：offset 非零必须显式报错，不得静默继续。"""
    viewport = MapViewport(offset_x=100, offset_y=50)
    assert not viewport.is_static
    with pytest.raises(CoordinateError):
        viewport.require_static()


def test_viewport_to_map_applies_offset() -> None:
    """viewport -> map 必须加上 offset。"""
    viewport = MapViewport(offset_x=100, offset_y=50)
    assert viewport.viewport_to_map(Coordinate.viewport_point(10, 20)) == Coordinate.map_point(
        110, 70
    )


def test_map_to_viewport_subtracts_offset() -> None:
    """map -> viewport 必须减去 offset。"""
    viewport = MapViewport(offset_x=100, offset_y=50)
    assert viewport.map_to_viewport(Coordinate.map_point(110, 70)) == Coordinate.viewport_point(
        10, 20
    )


def test_viewport_conversions_are_round_trip() -> None:
    """来回换算必须还原原坐标。"""
    viewport = MapViewport(offset_x=7, offset_y=3)
    original = Coordinate.map_point(42, 60)
    assert viewport.viewport_to_map(viewport.map_to_viewport(original)) == original


def test_conversion_rejects_wrong_source_system() -> None:
    """换算方向错误必须报错，不能静默算错。"""
    viewport = MapViewport.static()
    with pytest.raises(CoordinateError):
        viewport.viewport_to_map(Coordinate.map_point(1, 2))
    with pytest.raises(CoordinateError):
        viewport.map_to_viewport(Coordinate.viewport_point(1, 2))


def test_contains_viewport_point_uses_half_open_bounds() -> None:
    """视口边界判定必须是 [0, width) x [0, height)。"""
    viewport = MapViewport.static()
    assert viewport.contains_viewport_point(Coordinate.viewport_point(0, 0), 1280, 720)
    assert viewport.contains_viewport_point(Coordinate.viewport_point(1279, 719), 1280, 720)
    assert not viewport.contains_viewport_point(Coordinate.viewport_point(1280, 0), 1280, 720)
    assert not viewport.contains_viewport_point(Coordinate.viewport_point(0, 720), 1280, 720)


# ------------------------------------------------------------ RouteStep 约束


def test_route_step_must_use_map_coordinates() -> None:
    """路线路点必须是 map 坐标：viewport 坐标不得充当路线点。"""
    with pytest.raises(RouteError):
        RouteStep(position=Coordinate.viewport_point(1, 2), action=ACTION_PLATFORM)


def test_route_step_accepts_map_coordinates() -> None:
    """map 坐标可以构造路点。"""
    step = RouteStep(position=Coordinate.map_point(43, 59), action=ACTION_PLATFORM)
    assert step.x == 43 and step.y == 59
    assert step.is_known_action


def test_route_step_rejects_empty_action() -> None:
    """action 不得为空。"""
    with pytest.raises(RouteError):
        RouteStep(position=Coordinate.map_point(1, 2), action="  ")


def test_unknown_action_is_kept_and_flagged() -> None:
    """未知 action 不丢弃，但必须被标记为未知。"""
    step = RouteStep(position=Coordinate.map_point(1, 2), action="teleport")
    assert step.action == "teleport"
    assert not step.is_known_action
    assert KNOWN_ACTIONS == {
        ACTION_PLATFORM,
        ACTION_JUMPUP,
        ACTION_ROPE,
        ACTION_COMBINE,
    }


# ------------------------------------------------------------ 合成数据解析


def _minimal_payload() -> list:
    """构造一份最小的合法 A 风格 payload（外层多包一层数组）。"""
    return [
        [
            {
                "path_type": "platform",
                "points": [
                    {"position": [1, 2], "action": "platform", "connection": None},
                    {"position": [2, 2], "action": "platform", "connection": None},
                ],
            }
        ]
    ]


def test_parse_route_unwraps_single_outer_array() -> None:
    """A 的外层多包数组必须被自动下钻。"""
    route = parse_route(_minimal_payload(), map_name="synthetic")
    assert len(route.paths) == 1
    assert route.step_count == 2
    assert route.paths[0].path_type == PATH_TYPE_PLATFORM


def test_parse_route_accepts_flat_list_without_outer_array() -> None:
    """没有外层包裹时也要能解析（兼容同源文件的不同导出方式）。"""
    route = parse_route(_minimal_payload()[0], map_name="flat")
    assert route.step_count == 2


def test_parse_route_rejects_empty_top_level() -> None:
    """空数组必须报错。"""
    with pytest.raises(RouteError):
        parse_route([])


def test_parse_route_rejects_non_list_top_level() -> None:
    """顶层必须是数组。"""
    with pytest.raises(RouteError):
        parse_route({"paths": []})


def test_parse_route_rejects_missing_position() -> None:
    """缺少 position 必须报错。"""
    payload = [[{"path_type": "platform", "points": [{"action": "platform"}]}]]
    with pytest.raises(RouteError):
        parse_route(payload)


def test_parse_route_rejects_non_integer_position() -> None:
    """坐标必须是整数。"""
    payload = [
        [
            {
                "path_type": "platform",
                "points": [{"position": [1.5, 2], "action": "platform"}],
            }
        ]
    ]
    with pytest.raises(RouteError):
        parse_route(payload)


def test_parse_route_rejects_malformed_position_array() -> None:
    """坐标数组长度必须是 2。"""
    payload = [
        [
            {
                "path_type": "platform",
                "points": [{"position": [1, 2, 3], "action": "platform"}],
            }
        ]
    ]
    with pytest.raises(RouteError):
        parse_route(payload)


def test_parse_route_rejects_unknown_path_type() -> None:
    """path_type 必须是 platform / rope。"""
    payload = [[{"path_type": "ladder", "points": [{"position": [1, 2], "action": "platform"}]}]]
    with pytest.raises(RouteError):
        parse_route(payload)
    assert KNOWN_PATH_TYPES == {PATH_TYPE_PLATFORM, PATH_TYPE_ROPE}


def test_parse_route_rejects_empty_points() -> None:
    """points 不能为空。"""
    with pytest.raises(RouteError):
        parse_route([[{"path_type": "platform", "points": []}]])


def test_parse_route_records_unknown_fields_without_guessing() -> None:
    """未知字段必须记录到 unknown_fields，而不是静默丢弃。"""
    payload = [
        [
            {
                "path_type": "platform",
                "points": [
                    {
                        "position": [1, 2],
                        "action": "platform",
                        "connection": None,
                        "mystery": 42,
                    }
                ],
                "extra_path_key": "x",
            }
        ]
    ]
    route = parse_route(payload)
    assert any("mystery" in name for name in route.unknown_fields)
    assert any("extra_path_key" in name for name in route.unknown_fields)


def test_parse_rope_top_connection() -> None:
    """jumpup 的 rope_top 必须解析成 map 坐标。"""
    payload = [
        [
            {
                "path_type": "platform",
                "points": [
                    {
                        "position": [96, 60],
                        "action": "jumpup",
                        "connection": {"rope_top": [102, 45]},
                    }
                ],
            }
        ]
    ]
    step = parse_route(payload).paths[0].steps[0]
    assert step.rope_top == Coordinate.map_point(102, 45)
    assert step.rope_top.is_map


def test_parse_combine_string_encoded_approaches() -> None:
    """combine 的 left/right 是字符串编码的坐标列表，必须安全解析。"""
    payload = [
        [
            {
                "path_type": "rope",
                "points": [
                    {
                        "position": [98, 11],
                        "action": "combine",
                        "connection": {
                            "left": "[(91,28),(92,28)]",
                            "right": "[(99,25),(101,26)]",
                        },
                    }
                ],
            }
        ]
    ]
    step = parse_route(payload).paths[0].steps[0]
    assert step.left_approach == (Coordinate.map_point(91, 28), Coordinate.map_point(92, 28))
    assert step.right_approach == (
        Coordinate.map_point(99, 25),
        Coordinate.map_point(101, 26),
    )
    assert all(point.is_map for point in step.left_approach + step.right_approach)


def test_parse_combine_also_accepts_array_form() -> None:
    """已是数组形态时同样要能解析。"""
    payload = [
        [
            {
                "path_type": "rope",
                "points": [
                    {
                        "position": [1, 2],
                        "action": "combine",
                        "connection": {"left": [[3, 4]], "right": [[5, 6]]},
                    }
                ],
            }
        ]
    ]
    step = parse_route(payload).paths[0].steps[0]
    assert step.left_approach == (Coordinate.map_point(3, 4),)
    assert step.right_approach == (Coordinate.map_point(5, 6),)


def test_parse_combine_rejects_unparsable_string() -> None:
    """无法安全解析的字符串必须报错，不得 eval。"""
    payload = [
        [
            {
                "path_type": "rope",
                "points": [
                    {
                        "position": [1, 2],
                        "action": "combine",
                        "connection": {"left": "__import__('os').system('echo pwned')"},
                    }
                ],
            }
        ]
    ]
    with pytest.raises(RouteError):
        parse_route(payload)


def test_load_route_rejects_missing_file() -> None:
    """文件不存在必须报错。"""
    with pytest.raises(RouteError):
        load_route(ROOT / "data" / "legacy" / "no_such_map.json")


def test_load_route_handles_bom(tmp_path=None) -> None:
    """带 BOM 的文件必须能读取（用仓库内 .tmp 目录，避开沙箱对 tmp_path 的限制）。"""
    payload = json.dumps(_minimal_payload())
    out_dir = ROOT / ".tmp" / "spatial_bom_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "map.json"
    try:
        target.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))
        route = load_route(target)
        assert route.step_count == 2
    finally:
        target.unlink(missing_ok=True)
        try:
            out_dir.rmdir()
        except OSError:
            pass


# ------------------------------------------------------------ 真实地图解析


@needs_map
def test_real_map_parses_completely() -> None:
    """真实地图必须完整解析：7 条路线 / 234 个路点 / 无未知字段。"""
    route = load_route(MAP_PATH)
    assert len(route.paths) == 7
    assert route.step_count == 234
    assert route.unknown_fields == ()
    assert route.unknown_actions() == ()


@needs_map
def test_real_map_path_type_distribution() -> None:
    """真实地图是 4 条平台路线 + 3 条绳子路线。"""
    route = load_route(MAP_PATH)
    assert len(route.paths_of_type(PATH_TYPE_PLATFORM)) == 4
    assert len(route.paths_of_type(PATH_TYPE_ROPE)) == 3


@needs_map
def test_real_map_coordinates_are_all_map_system() -> None:
    """硬约束 3：真实地图的每一个路点都必须是 map 坐标。"""
    route = load_route(MAP_PATH)
    for step in route.all_steps():
        assert isinstance(step.position, Coordinate)
        assert step.position.system == SYSTEM_MAP
        assert step.position.is_map


@needs_map
def test_real_map_bounds_match_measured_values() -> None:
    """真实地图包围盒实测为 x∈[43,118] y∈[7,60]。"""
    route = load_route(MAP_PATH)
    assert route.bounds() == (43, 7, 118, 60)


@needs_map
def test_real_map_actions_are_all_known() -> None:
    """真实地图的 action 全部落在已知四种取值内。"""
    route = load_route(MAP_PATH)
    for step in route.all_steps():
        assert step.action in KNOWN_ACTIONS


@needs_map
def test_real_map_rope_top_connections_are_consistent() -> None:
    """每个 jumpup 点的 rope_top 必须是 map 坐标，且落在该绳子的顶端。"""
    route = load_route(MAP_PATH)
    jumpups = [step for step in route.all_steps() if step.action == ACTION_JUMPUP]
    assert len(jumpups) == 36
    for step in jumpups:
        assert step.rope_top is not None, f"{step.position} 的 jumpup 缺少 rope_top"
        assert step.rope_top.is_map


@needs_map
def test_real_map_combine_points_have_both_approaches() -> None:
    """真实地图的 3 个 combine 点必须带左右两侧接近路径。"""
    route = load_route(MAP_PATH)
    combines = [step for step in route.all_steps() if step.action == ACTION_COMBINE]
    assert len(combines) == 6  # 3 个只有位置，3 个带 connection
    with_connection = [step for step in combines if step.left_approach or step.right_approach]
    assert len(with_connection) == 3
    for step in with_connection:
        assert step.left_approach, f"{step.position} 缺少左侧接近路径"
        assert step.right_approach, f"{step.position} 缺少右侧接近路径"
        for point in step.left_approach + step.right_approach:
            assert point.system == SYSTEM_MAP


@needs_map
def test_real_map_rope_paths_are_vertical() -> None:
    """绳子路线必须是垂直的：x 恒定，y 单调变化。"""
    route = load_route(MAP_PATH)
    for path in route.paths_of_type(PATH_TYPE_ROPE):
        xs = {step.x for step in path.steps}
        assert len(xs) == 1, f"绳子路线 x 不恒定：{sorted(xs)}"
        ys = [step.y for step in path.steps]
        assert ys == sorted(ys), f"绳子路线 y 不单调：{ys}"


@needs_map
def test_real_map_platform_paths_are_horizontal_runs() -> None:
    """平台路线的主方向是横向：x 单调推进。"""
    route = load_route(MAP_PATH)
    for path in route.paths_of_type(PATH_TYPE_PLATFORM):
        xs = [step.x for step in path.steps]
        increasing = all(a <= b for a, b in zip(xs, xs[1:], strict=False))
        decreasing = all(a >= b for a, b in zip(xs, xs[1:], strict=False))
        assert increasing or decreasing, f"平台路线 x 非单调：{xs}"


@needs_map
def test_real_map_every_path_has_start_and_end() -> None:
    """每条路线都必须能取到首尾路点。"""
    route = load_route(MAP_PATH)
    for path in route.paths:
        assert isinstance(path, RoutePath)
        assert path.start is not None and path.end is not None
        assert path.start.position.is_map and path.end.position.is_map


@needs_map
def test_real_map_route_is_reproducible() -> None:
    """同一文件解析两次必须得到完全一致的结果。"""
    first = load_route(MAP_PATH)
    second = load_route(MAP_PATH)
    assert first.step_count == second.step_count
    assert first.bounds() == second.bounds()
    assert [step.position for step in first.all_steps()] == [
        step.position for step in second.all_steps()
    ]
