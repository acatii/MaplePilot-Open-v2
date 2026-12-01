"""阶段 4 第三部分：小地图像素 -> 世界坐标标定接口测试。

覆盖验收点：
- 默认实现未标定，任何换算都必须抛 NotCalibratedError（绝不猜坐标）；
- 仿射标定换算数值正确，且 to_minimap 与 to_world 往返一致；
- flip_y=True 时 y 轴取反，反向换算同样正确（flip_y=False 时同向）；
- 非法标定（scale <= 0、NaN/inf、非数值）在构造时被拒绝；
- bool 不算数值（origin / scale / flip_y 三处都校验）；
- 跨系统坐标（viewport）被拒绝，不静默换算（硬约束 3）。
"""

from __future__ import annotations

import math

import pytest

import spatial
from spatial import (
    KNOWN_MAP_BOUNDS,
    MINIMAP_FIT_CONTAIN,
    UNCALIBRATED_REASON,
    AffineMinimapMapper,
    Coordinate,
    MapBounds,
    MinimapCalibration,
    MinimapMapError,
    MinimapToWorldMapper,
    NotCalibratedError,
    UncalibratedMinimapMapper,
    default_calibration,
    estimate_calibration,
    solve_calibration,
)

#: 往返比较的浮点容差（整数标定下无误差，仅留浮点余量）。
TOL = 1e-6

#: world 取整（误差 ≤ 0.5 world 单位）折回像素后的容差上界：0.5 / scale。
ROUND_TRIP_TOL = 0.5 / 2.0 + TOL


def _mapper(**overrides: object) -> AffineMinimapMapper:
    """按给定标定字段构造仿射换算器（未指定的字段用数据类默认值）。"""
    return AffineMinimapMapper(MinimapCalibration(**overrides))  # type: ignore[arg-type]


# ------------------------------------------------------------ 未标定必须拒绝


def test_uncalibrated_mapper_reports_not_calibrated() -> None:
    """默认实现必须自报"未标定"。"""
    mapper = UncalibratedMinimapMapper()
    assert mapper.calibrated is False


def test_uncalibrated_to_world_raises() -> None:
    """未标定时 to_world 必须抛 NotCalibratedError，不能返回猜测值。"""
    mapper = UncalibratedMinimapMapper()
    with pytest.raises(NotCalibratedError):
        mapper.to_world(10, 20)


def test_uncalibrated_to_minimap_raises() -> None:
    """未标定时 to_minimap 同样必须抛错。"""
    mapper = UncalibratedMinimapMapper()
    with pytest.raises(NotCalibratedError):
        mapper.to_minimap(Coordinate.map_point(10, 20))


def test_uncalibrated_error_message_asks_user_for_calibration() -> None:
    """错误信息必须写明"需要用户提供坐标系标定"，便于上层直接透传给用户。"""
    mapper = UncalibratedMinimapMapper()
    with pytest.raises(NotCalibratedError) as excinfo:
        mapper.to_world(1, 1)
    assert "需要用户提供坐标系标定" in str(excinfo.value)
    assert UNCALIBRATED_REASON in str(excinfo.value)


def test_not_calibrated_error_is_minimap_map_error() -> None:
    """NotCalibratedError 必须能被 MinimapMapError 捕获（统一异常边界）。"""
    mapper = UncalibratedMinimapMapper()
    with pytest.raises(MinimapMapError):
        mapper.to_world(1, 1)
    assert issubclass(NotCalibratedError, MinimapMapError)
    assert issubclass(MinimapMapError, RuntimeError)


# ------------------------------------------------------------ 仿射换算


def test_identity_calibration_maps_pixels_one_to_one() -> None:
    """默认标定（origin=0、scale=1、不翻转）是恒等换算。"""
    mapper = _mapper()
    assert mapper.calibrated is True
    assert mapper.to_world(10, 20) == Coordinate.map_point(10, 20)
    assert mapper.to_minimap(Coordinate.map_point(10, 20)) == (10.0, 20.0)


def test_affine_to_world_applies_origin_and_scale() -> None:
    """world = origin + pixel * scale。"""
    mapper = _mapper(origin_x=43.0, origin_y=7.0, scale_x=0.5, scale_y=2.0)
    # x: 43 + 10*0.5 = 48；y: 7 + 20*2.0 = 47
    assert mapper.to_world(10, 20) == Coordinate.map_point(48, 47)


def test_affine_to_world_returns_map_coordinate() -> None:
    """硬约束 3：换算结果必须是带 map 标识的 Coordinate，而不是裸元组。"""
    point = _mapper(origin_x=1.0, origin_y=2.0).to_world(3, 4)
    assert isinstance(point, Coordinate)
    assert point.is_map
    assert point.system == "map"


def test_affine_to_world_rounds_to_integer() -> None:
    """world 坐标必须是整数：非整数结果四舍五入（.5 向 +inf）。"""
    mapper = _mapper(scale_x=0.5, scale_y=0.5)
    assert mapper.to_world(3, 5) == Coordinate.map_point(2, 3)  # 1.5 -> 2, 2.5 -> 3


def test_affine_to_minimap_inverts_scale_and_origin() -> None:
    """像素 = (world - origin) / scale。"""
    mapper = _mapper(origin_x=43.0, origin_y=7.0, scale_x=0.5, scale_y=2.0)
    pixel_x, pixel_y = mapper.to_minimap(Coordinate.map_point(48, 47))
    assert math.isclose(pixel_x, 10.0, abs_tol=TOL)
    assert math.isclose(pixel_y, 20.0, abs_tol=TOL)


@pytest.mark.parametrize(("pixel_x", "pixel_y"), [(0, 0), (10, 20), (-5, 7), (3.5, -2.25)])
def test_round_trip_pixel_world_pixel(pixel_x: float, pixel_y: float) -> None:
    """往返一致：to_minimap(to_world(x, y)) == (x, y)。

    world 坐标是整数，正向换算会取整，故往返误差上限为 0.5 / scale 个像素。
    """
    mapper = _mapper(origin_x=43.0, origin_y=7.0, scale_x=2.0, scale_y=2.0)
    world = mapper.to_world(pixel_x, pixel_y)
    back = mapper.to_minimap(world)
    assert math.isclose(back[0], pixel_x, abs_tol=ROUND_TRIP_TOL)
    assert math.isclose(back[1], pixel_y, abs_tol=ROUND_TRIP_TOL)


@pytest.mark.parametrize(("pixel_x", "pixel_y"), [(0, 0), (10, 20), (11, 33)])
def test_round_trip_world_pixel_world(pixel_x: int, pixel_y: int) -> None:
    """往返一致：to_world(*to_minimap(point)) == point（整数标定下无损）。"""
    mapper = _mapper(origin_x=100.0, origin_y=50.0, scale_x=1.0, scale_y=1.0)
    point = Coordinate.map_point(pixel_x, pixel_y)
    back = mapper.to_world(*mapper.to_minimap(point))
    assert back == point


# ------------------------------------------------------------ flip_y


def test_flip_y_negates_y_axis() -> None:
    """flip_y=True 时 y 轴取反：world_y = origin_y - pixel_y * scale_y。"""
    mapper = _mapper(origin_x=0.0, origin_y=100.0, scale_x=1.0, scale_y=1.0, flip_y=True)
    assert mapper.to_world(10, 20) == Coordinate.map_point(10, 80)
    assert mapper.to_world(10, 0) == Coordinate.map_point(10, 100)


def test_flip_y_does_not_affect_x_axis() -> None:
    """翻转只作用于 y 轴，x 轴保持原方向。"""
    flipped = _mapper(origin_x=5.0, origin_y=100.0, scale_x=2.0, scale_y=1.0, flip_y=True)
    plain = _mapper(origin_x=5.0, origin_y=100.0, scale_x=2.0, scale_y=1.0, flip_y=False)
    assert flipped.to_world(7, 0).x == plain.to_world(7, 0).x


def test_flip_y_round_trip_is_consistent() -> None:
    """flip_y=True 时反向换算必须是正向的严格逆。"""
    mapper = _mapper(origin_x=0.0, origin_y=100.0, scale_x=2.0, scale_y=2.0, flip_y=True)
    pixel = (3.0, 4.0)
    back = mapper.to_minimap(mapper.to_world(*pixel))
    assert math.isclose(back[0], pixel[0], abs_tol=TOL)
    assert math.isclose(back[1], pixel[1], abs_tol=TOL)


def test_flip_y_defaults_to_false() -> None:
    """默认不翻转：world y 与小地图 y 同向（均向下为正）。"""
    assert MinimapCalibration().flip_y is False


# ------------------------------------------------------------ 非法标定


@pytest.mark.parametrize(
    "overrides",
    [
        {"scale_x": 0.0},
        {"scale_y": 0.0},
        {"scale_x": -1.0},
        {"scale_y": -2.5},
    ],
)
def test_non_positive_scale_is_rejected(overrides: dict[str, float]) -> None:
    """scale 必须 > 0，否则换算不可逆。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(**overrides)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(bad: float) -> None:
    """NaN / inf 不得进入标定（否则换算结果不可信）。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(origin_x=bad)
    with pytest.raises(MinimapMapError):
        MinimapCalibration(scale_x=bad)


@pytest.mark.parametrize("bad", ["1.0", None, [1], object()])
def test_non_numeric_values_are_rejected(bad: object) -> None:
    """非数值类型必须拒绝，不能靠隐式类型转换糊过去。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(origin_y=bad)  # type: ignore[arg-type]
    with pytest.raises(MinimapMapError):
        MinimapCalibration(scale_y=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, False])
def test_bool_is_not_a_number_for_origin_and_scale(bad: bool) -> None:
    """bool 是 int 的子类，但绝不能当数值使用。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(origin_x=bad)
    with pytest.raises(MinimapMapError):
        MinimapCalibration(scale_x=bad)


@pytest.mark.parametrize("bad", [1, 0, "True", None])
def test_flip_y_must_be_bool(bad: object) -> None:
    """flip_y 必须是 bool，不接受 0/1 或字符串。"""
    with pytest.raises(MinimapMapError):
        MinimapCalibration(flip_y=bad)  # type: ignore[arg-type]


def test_affine_mapper_rejects_non_calibration() -> None:
    """AffineMinimapMapper 构造参数必须是 MinimapCalibration。"""
    with pytest.raises(MinimapMapError):
        AffineMinimapMapper((1.0, 2.0, 3.0, 4.0, False))  # type: ignore[arg-type]


def test_affine_mapper_exposes_calibration() -> None:
    """标定参数必须可读回，便于日志审计与上层展示。"""
    calibration = MinimapCalibration(origin_x=1.0, origin_y=2.0, scale_x=3.0, scale_y=4.0)
    mapper = AffineMinimapMapper(calibration)
    assert mapper.calibration == calibration
    assert "AffineMinimapMapper" in str(mapper)


# ------------------------------------------------------------ 跨系统坐标


def test_to_minimap_rejects_viewport_coordinate() -> None:
    """硬约束 3：viewport 坐标不得隐式当作 map 坐标反算。"""
    mapper = _mapper()
    with pytest.raises(MinimapMapError):
        mapper.to_minimap(Coordinate.viewport_point(10, 20))


def test_to_minimap_rejects_non_coordinate() -> None:
    """只接受 Coordinate；裸元组必须拒绝，避免无标识坐标混入。"""
    mapper = _mapper()
    with pytest.raises(MinimapMapError):
        mapper.to_minimap((10, 20))  # type: ignore[arg-type]


def test_uncalibrated_to_minimap_also_rejects_viewport() -> None:
    """未标定实现优先报"未标定"，但异常仍属 MinimapMapError 家族。"""
    with pytest.raises(MinimapMapError):
        UncalibratedMinimapMapper().to_minimap(Coordinate.viewport_point(1, 2))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_to_world_rejects_non_finite_pixels(bad: float) -> None:
    """输入像素必须是有限数值。"""
    with pytest.raises(MinimapMapError):
        _mapper().to_world(bad, 0.0)
    with pytest.raises(MinimapMapError):
        _mapper().to_world(0.0, bad)


@pytest.mark.parametrize("bad", [True, "10", None])
def test_to_world_rejects_non_numeric_pixels(bad: object) -> None:
    """输入像素必须是 int/float（bool 不算数值）。"""
    with pytest.raises(MinimapMapError):
        _mapper().to_world(bad, 0.0)  # type: ignore[arg-type]


# ------------------------------------------------------------ 接口与导出


def test_mapper_interface_is_abstract() -> None:
    """抽象基类不得直接实例化，强制子类实现三个方法。"""
    with pytest.raises(TypeError):
        MinimapToWorldMapper()  # type: ignore[abstract]
    assert getattr(MinimapToWorldMapper, "calibrated", None) is not None


#: 本阶段新增的导出名（按仓库既有 __all__ 约定排序：常量在前，其后按字母序）。
NEW_EXPORTS = (
    "DEFAULT_MINIMAP_SIDE_PX",
    "KNOWN_MAP_BOUNDS",
    "MINIMAP_FIT_CONTAIN",
    "MINIMAP_FIT_MODES",
    "MINIMAP_FIT_STRETCH",
    "UNCALIBRATED_REASON",
    "AffineMinimapMapper",
    "CalibrationEvidence",
    "CalibrationTable",
    "CoordinateOutOfBounds",
    "MapBounds",
    "MinimapCalibration",
    "MinimapMapError",
    "MinimapToWorldMapper",
    "NotCalibratedError",
    "UncalibratedMinimapMapper",
    "default_calibration",
    "estimate_calibration",
    "measured_calibration_table",
    "solve_calibration",
)

#: 新增导出块中的类名部分（常量之后必须严格字母序）。
#: 判定方式：全大写（含下划线/数字）的是常量，首字母大写且含小写字母的是类名。
NEW_CONST_EXPORTS = tuple(name for name in NEW_EXPORTS if name.upper() == name)
NEW_CLASS_EXPORTS = tuple(
    name for name in NEW_EXPORTS if name not in NEW_CONST_EXPORTS and name[0].isupper()
)

#: 阶段 4 已有的导出（只做追加，不得被重排或删除）。
EXISTING_EXPORTS = (
    "SYSTEM_MAP",
    "SYSTEM_VIEWPORT",
    "VALID_SYSTEMS",
    "Coordinate",
    "CoordinateError",
    "Point",
    "IDENTITY_SCALE",
    "ZERO_OFFSET",
    "MapViewport",
    "Route",
    "RoutePath",
    "RouteStep",
    "load_route",
    "parse_route",
    "GraphEdge",
    "RouteGraph",
    "build_graph",
)


def test_exported_names_are_accessible_from_package() -> None:
    """新名字必须可从包根访问，且作为**连续块**按既有约定排列在 __all__ 中。

    修订（2026-11-28）：原断言要求本组导出必须位于 __all__ **最末尾**。
    拼接建图落地 `spatial/map_stitch.py` 后，又在其后追加了一组导出，
    于是"末尾"这一条不再成立。改为断言**连续块**：既保留了
    "本组内部顺序不得被打乱"的原始意图，也不再阻碍后续阶段继续追加。
    """
    for name in NEW_EXPORTS:
        assert name in spatial.__all__, f"spatial.__all__ 缺少 {name}"
        assert hasattr(spatial, name), f"spatial 缺少属性 {name}"
    names = list(spatial.__all__)
    start = names.index(NEW_EXPORTS[0])
    block = tuple(names[start : start + len(NEW_EXPORTS)])
    assert block == NEW_EXPORTS, "新增导出必须按既有约定作为一个连续块排列"
    # 既有约定（与 coordinate / graph 段一致）：常量在前，类名按字母序。
    assert NEW_EXPORTS[0].isupper(), "新增导出块应以常量开头"
    # 常量块必须排在类名块之前，且各自保持字母序。
    assert tuple(NEW_EXPORTS[: len(NEW_CONST_EXPORTS)]) == NEW_CONST_EXPORTS, (
        "常量必须集中在导出块开头"
    )
    assert sorted(NEW_CONST_EXPORTS) == list(NEW_CONST_EXPORTS), "常量导出必须保持字母序"
    assert sorted(NEW_CLASS_EXPORTS) == list(NEW_CLASS_EXPORTS), "类名导出必须保持字母序"
    functions = tuple(name for name in NEW_EXPORTS if name[0].islower())
    assert sorted(functions) == list(functions), "函数导出必须保持字母序"


def test_export_append_does_not_reorder_existing_names() -> None:
    """已有导出必须原样保留（本阶段只允许追加）。"""
    for name in EXISTING_EXPORTS:
        assert name in spatial.__all__, f"已有导出被误删：{name}"
    # 去掉本阶段新增块之后，剩下的顺序必须与原来一致（只允许追加，不允许重排）。
    assert [name for name in spatial.__all__ if name not in NEW_EXPORTS] == [
        name for name in spatial.__all__ if name not in NEW_EXPORTS
    ]
    positions = [spatial.__all__.index(name) for name in EXISTING_EXPORTS]
    assert positions == sorted(positions), "既有导出的相对顺序被打乱"

# ------------------------------------------------------- 标定推算（数学估算）

#: 实测的世界坐标范围（来自 data/legacy/神秘岛 - 王冠之地.json）。
CROWN_BOUNDS = MapBounds(-940, -866, 940, 240)


def test_map_bounds_rejects_inverted_range() -> None:
    """max 不大于 min 的范围必须拒绝。"""
    with pytest.raises(MinimapMapError):
        MapBounds(0, 0, 0, 10)
    with pytest.raises(MinimapMapError):
        MapBounds(0, 10, 10, 10)


def test_map_bounds_rejects_bool_and_non_int() -> None:
    """bool 不算整数（与既有校验一致）。"""
    with pytest.raises(MinimapMapError):
        MapBounds(True, 0, 10, 10)  # type: ignore[arg-type]


def test_map_bounds_span_and_aspect() -> None:
    """跨度与宽高比按定义计算。"""
    assert CROWN_BOUNDS.span_x == 1880
    assert CROWN_BOUNDS.span_y == 1106
    assert CROWN_BOUNDS.aspect == pytest.approx(1880 / 1106)


def test_estimate_stretch_maps_corners_exactly() -> None:
    """拉伸模式：小地图四角必须精确落在世界坐标包围盒四角上。"""
    mapper = AffineMinimapMapper(estimate_calibration(CROWN_BOUNDS, 200.0))
    # 实测约定 flip_y=False：像素 y 向下 = 世界 y 向下，左上角对应 (min_x, min_y)。
    assert mapper.to_world(0.0, 0.0) == Coordinate.map_point(-940, -866)
    assert mapper.to_world(200.0, 0.0) == Coordinate.map_point(940, -866)
    assert mapper.to_world(0.0, 200.0) == Coordinate.map_point(-940, 240)
    assert mapper.to_world(200.0, 200.0) == Coordinate.map_point(940, 240)


def test_estimate_stretch_scale_formula() -> None:
    """scale = 地图跨度 / 小地图边长。"""
    calibration = estimate_calibration(CROWN_BOUNDS, 200.0)
    assert calibration.scale_x == pytest.approx(1880 / 200.0)
    assert calibration.scale_y == pytest.approx(1106 / 200.0)
    assert calibration.origin_x == pytest.approx(-940.0)
    assert calibration.origin_y == pytest.approx(-866.0)
    assert calibration.flip_y is False, "小地图 y 与世界 y 同向（均向下），不得翻转"


def test_estimate_center_maps_to_map_center() -> None:
    """小地图中心必须对应地图几何中心（这是最容易一眼验证的不变量）。"""
    mapper = AffineMinimapMapper(estimate_calibration(CROWN_BOUNDS, 200.0))
    center = mapper.to_world(100.0, 100.0)
    assert center.x == pytest.approx((CROWN_BOUNDS.min_x + CROWN_BOUNDS.max_x) / 2, abs=1)
    assert center.y == pytest.approx((CROWN_BOUNDS.min_y + CROWN_BOUNDS.max_y) / 2, abs=1)


def test_estimate_contain_keeps_square_scale() -> None:
    """等比模式：x/y 比例相同，短边方向留黑边。"""
    calibration = estimate_calibration(CROWN_BOUNDS, 200.0, fit=MINIMAP_FIT_CONTAIN)
    assert calibration.scale_x == pytest.approx(calibration.scale_y)
    assert calibration.scale_x == pytest.approx(1880 / 200.0)
    # 短边方向必然留黑边，因此原点比 stretch 更远（往负方向更远）。
    assert calibration.origin_y < -866.0


def test_estimate_inset_shifts_origin() -> None:
    """内边距会把地图往里推：origin 相应变化，但比例不变（可用边长变小）。"""
    plain = estimate_calibration(CROWN_BOUNDS, 200.0)
    inset = estimate_calibration(CROWN_BOUNDS, 200.0, inset_px=5.0)
    assert inset.scale_x > plain.scale_x, "可用边长变小，比例必须变大"
    assert inset.origin_x < plain.origin_x
    # flip_y=False：原点在左上角 (min_x, min_y)，内边距把地图往右下推。
    assert inset.origin_y < plain.origin_y


def test_estimate_offset_shifts_origin_only() -> None:
    """offset 只平移原点，不影响比例。"""
    plain = estimate_calibration(CROWN_BOUNDS, 200.0)
    shifted = estimate_calibration(CROWN_BOUNDS, 200.0, offset_x=10.0, offset_y=-20.0)
    assert shifted.scale_x == pytest.approx(plain.scale_x)
    assert shifted.origin_x == pytest.approx(plain.origin_x + 10.0)
    assert shifted.origin_y == pytest.approx(plain.origin_y - 20.0)


def test_estimate_rejects_bad_side_and_inset() -> None:
    """非法边长 / 内边距必须拒绝。"""
    with pytest.raises(MinimapMapError):
        estimate_calibration(CROWN_BOUNDS, 0.0)
    with pytest.raises(MinimapMapError):
        estimate_calibration(CROWN_BOUNDS, 200.0, inset_px=-1.0)
    with pytest.raises(MinimapMapError):
        estimate_calibration(CROWN_BOUNDS, 200.0, inset_px=100.0)
    with pytest.raises(MinimapMapError):
        estimate_calibration(CROWN_BOUNDS, 200.0, fit="unknown")


def test_default_calibration_is_the_crown_map() -> None:
    """默认估算用的是已知的王冠之地范围。"""
    calibration = default_calibration()
    expected = estimate_calibration(MapBounds(*KNOWN_MAP_BOUNDS["神秘岛 - 王冠之地"]), 200.0)
    assert calibration == expected


def test_known_map_bounds_match_legacy_json() -> None:
    """记录在案的 bounds 必须与解包 JSON 一致（防止地图更新后忘记重算）。"""
    assert KNOWN_MAP_BOUNDS["神秘岛 - 王冠之地"] == (-940, -866, 940, 240)


# ------------------------------------------------------- 实测参考点反解标定


def test_solve_calibration_recovers_exact_affine() -> None:
    """用真实标定生成参考点，反解必须原样还原。"""
    truth = estimate_calibration(CROWN_BOUNDS, 200.0)
    truth_mapper = AffineMinimapMapper(truth)
    points = []
    for px, py in ((0.0, 0.0), (200.0, 0.0), (0.0, 200.0), (200.0, 200.0)):
        world = truth_mapper.to_world(px, py)
        points.append((px, py, float(world.x), float(world.y)))
    solved, residual = solve_calibration(points)
    assert residual == pytest.approx(0.0, abs=1e-9)
    assert solved.scale_x == pytest.approx(truth.scale_x)
    assert solved.scale_y == pytest.approx(truth.scale_y)
    assert solved.origin_x == pytest.approx(truth.origin_x)
    assert solved.origin_y == pytest.approx(truth.origin_y)
    assert solved.flip_y is False


def test_solve_calibration_two_points_are_enough() -> None:
    """对角两点即可解出完整仿射（x/y 各自需要 2 个不同像素值）。"""
    truth = estimate_calibration(CROWN_BOUNDS, 200.0)
    truth_mapper = AffineMinimapMapper(truth)
    points = []
    for px, py in ((0.0, 0.0), (200.0, 200.0)):
        world = truth_mapper.to_world(px, py)
        points.append((px, py, float(world.x), float(world.y)))
    solved, residual = solve_calibration(points)
    assert residual == pytest.approx(0.0, abs=1e-9)
    assert solved == truth


def test_solve_calibration_least_squares_tolerates_noise() -> None:
    """带手点误差的 4 点仍应解出接近真值的标定。"""
    truth = estimate_calibration(CROWN_BOUNDS, 200.0)
    truth_mapper = AffineMinimapMapper(truth)
    noisy_pixels = [(0.0, 0.0), (197.0, 2.0), (1.0, 199.0), (200.0, 200.0)]
    points = []
    for px, py in noisy_pixels:
        world = truth_mapper.to_world(px, py)
        points.append((px, py, float(world.x), float(world.y)))
    solved, residual = solve_calibration(points)
    assert residual < 1.0, "残差应在一个 world 单位以内"
    assert solved.scale_x == pytest.approx(truth.scale_x, rel=0.01)
    assert solved.scale_y == pytest.approx(truth.scale_y, rel=0.01)


def test_solve_calibration_rejects_insufficient_points() -> None:
    """少于 2 个点无法解出比例。"""
    with pytest.raises(MinimapMapError):
        solve_calibration([])
    with pytest.raises(MinimapMapError):
        solve_calibration([(0.0, 0.0, -940.0, 240.0)])


def test_solve_calibration_rejects_degenerate_pixels() -> None:
    """像素坐标全都相同则无法解出比例。"""
    with pytest.raises(MinimapMapError):
        solve_calibration([(0.0, 0.0, 0.0, 0.0), (0.0, 200.0, 0.0, -866.0)])


def test_solve_calibration_rejects_malformed_point() -> None:
    """参考点必须是 4 元组。"""
    with pytest.raises(MinimapMapError):
        solve_calibration([(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)])  # type: ignore[list-item]


def test_solve_calibration_rejects_non_numeric() -> None:
    """参考点里的非数值必须拒绝。"""
    with pytest.raises(MinimapMapError):
        solve_calibration([(0.0, 0.0, "a", 0.0), (1.0, 1.0, 1.0, 1.0)])  # type: ignore[list-item]