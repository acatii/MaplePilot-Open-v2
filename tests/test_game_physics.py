"""tests for knowledge.physics：官方物理常量与派生量。

重点验证 force -> acceleration 的换算与物理自洽性。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from knowledge.physics import CHARACTER_MASS, GamePhysics, load_physics


def test_character_mass_is_100() -> None:
    """统一质量假设必须是 100（总监拍板）。"""
    assert CHARACTER_MASS == 100.0


def test_default_physics_matches_official_values() -> None:
    """内置默认值必须与参考数据源 Physics.img 一致。"""
    p = GamePhysics()
    assert p.walk_speed == 125.0
    assert p.walk_force == 140000.0
    assert p.walk_drag == 80000.0
    assert p.gravity_acc == 2000.0
    assert p.jump_speed == 555.0
    assert p.fall_speed == 670.0


def test_push_accel_is_force_over_mass() -> None:
    """推力加速度 = walkForce / mass。"""
    p = GamePhysics()
    assert p.push_accel == pytest.approx(1400.0)


def test_drag_accel_is_force_over_mass() -> None:
    """阻力加速度 = walkDrag / mass。"""
    p = GamePhysics()
    assert p.drag_accel == pytest.approx(800.0)


def test_force_ratio_matches_official_ratio() -> None:
    """推力/阻力比值必须等于官方比值 1.75（与质量假设无关）。"""
    p = GamePhysics()
    official_ratio = p.walk_force / p.walk_drag
    derived_ratio = p.push_accel / p.drag_accel
    assert derived_ratio == pytest.approx(official_ratio)
    assert derived_ratio == pytest.approx(1.75)


def test_max_speed_unchanged() -> None:
    """最大速度与官方一致，且与旧值相同（无需改）。"""
    p = GamePhysics()
    assert p.max_speed == 125.0


def test_brake_time_and_distance_are_consistent() -> None:
    """刹车时间与距离互相自洽：dist = v * t / 2。"""
    p = GamePhysics()
    assert p.brake_time_seconds == pytest.approx(125.0 / 800.0)
    assert p.brake_distance == pytest.approx(125.0 ** 2 / (2 * 800.0))
    assert p.brake_distance == pytest.approx(p.max_speed * p.brake_time_seconds / 2)


def test_jump_physics_uses_projectile_motion() -> None:
    """跳跃滞空时间 = 2*v/g，最大高度 = v^2/(2g)。"""
    p = GamePhysics()
    assert p.jump_air_time == pytest.approx(2 * 555.0 / 2000.0)
    assert p.jump_height == pytest.approx(555.0 ** 2 / (2 * 2000.0))


def test_jump_height_is_plausible() -> None:
    """满跳高度应在 50~100 world px（角色约 60px 高）。"""
    p = GamePhysics()
    assert 50.0 < p.jump_height < 100.0, f"跳跃高度 {p.jump_height:.1f} 不合理"


def test_load_physics_reads_real_file() -> None:
    """能从真实 physics.json 读取。"""
    path = Path("knowledge/maps/beidou_raw/physics.json")
    if not path.is_file():
        pytest.skip("缺少 physics.json")
    p = load_physics()
    assert p.walk_speed == 125.0
    assert p.gravity_acc == 2000.0


def test_load_physics_falls_back_when_missing(tmp_path: Path) -> None:
    """文件不存在时返回默认值，不抛异常。"""
    p = load_physics(tmp_path / "nope.json")
    assert p.walk_speed == 125.0
    assert p.gravity_acc == 2000.0


def test_load_physics_handles_corrupt_file(tmp_path: Path) -> None:
    """损坏的 JSON 回退到默认值。"""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    p = load_physics(bad)
    assert p.walk_speed == 125.0


def test_load_physics_overrides_from_file(tmp_path: Path) -> None:
    """文件里的值会覆盖默认值。"""
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({"walkSpeed": 200.0, "gravityAcc": 3000.0}), encoding="utf-8")
    p = load_physics(custom)
    assert p.walk_speed == 200.0
    assert p.gravity_acc == 3000.0
    # 未提供的字段保持默认
    assert p.walk_force == 140000.0


def test_physics_json_has_all_keys() -> None:
    """参考数据源导出的 physics.json 必须含全部 19 个常量。"""
    path = Path("knowledge/maps/beidou_raw/physics.json")
    if not path.is_file():
        pytest.skip("缺少 physics.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "walkForce", "walkSpeed", "walkDrag", "slipForce", "slipSpeed",
        "floatDrag1", "floatDrag2", "floatCoefficient",
        "swimForce", "swimSpeed", "flyForce", "flySpeed",
        "gravityAcc", "fallSpeed", "jumpSpeed",
        "maxFriction", "minFriction", "swimSpeedDec", "flyJumpDec",
    }
    missing = expected - set(raw)
    assert not missing, f"physics.json 缺少：{sorted(missing)}"
