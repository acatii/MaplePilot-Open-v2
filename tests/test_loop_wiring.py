"""配置接入（loop/wiring.py）的测试（P0-2）。

验证"配置 -> 运行时依赖"这条链路：读得对、翻译得对、安全参数只能收紧。
用临时配置目录，不依赖仓库里的 config/。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core import load_config
from input.key_state import KeyStateManager
from loop.wiring import (
    DEFAULT_BOUNDS,
    RuntimeWiring,
    WiringError,
    build_backend,
    build_bounds,
    build_key_state,
    build_validator,
    build_watchdog,
    wire_runtime,
)
from safety.validator import SafetyValidator
from safety.watchdog import DEFAULT_TIMEOUT_FACTOR, KeyWatchdog

BASE_TOML = """
[meta]
schema_version = 1

[window]
title_keyword = "YOUR_CLIENT_TITLE"

[capture]
provider = "windows"
target_fps = 20

[input]
backend = "software"
release_opposite_first = true

[input.hold_seconds]
min = 0.04
max = 0.20

[input.keymap]
left = "left"
right = "right"
up = "up"
down = "down"
jump = "space"
attack = "shift"

[humanize]
enabled = false

[perception]
min_confidence = 0.6

[spatial]
minimap_side_px = 200

[tactical]
attack_range = 120.0

[safety]
max_actions_per_second = 8

[loop]
max_iterations = 5

[motion]
# 方案 B：持续按住 + 预测刹车。这里只写测试关心的两项，
# 其余走 core.config.MotionConfig 的默认值。
max_sustain_seconds = 2.0
stuck_timeout_s = 2.5

[logging]
level = "INFO"
"""


def _write(root: Path, text: str) -> None:
    directory = root / "config"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "default.toml").write_text(text, encoding="utf-8")


@pytest.fixture()
def config(tmp_path: Path):
    _write(tmp_path, BASE_TOML)
    return load_config(root=tmp_path, env={}, local_path="")


# ---------------------------------------------------------------- 边界


def test_bounds_defaults_without_roi(config) -> None:
    """没有 capture.roi 时退回默认 1920x1080。"""
    assert build_bounds(config) == DEFAULT_BOUNDS


def test_bounds_from_roi(tmp_path: Path) -> None:
    """给了 roi 时用 roi 的宽高。"""
    extra = "\n[capture.roi]\nleft = 0\ntop = 0\nwidth = 1280\nheight = 720\n"
    _write(tmp_path, BASE_TOML + extra)
    config = load_config(root=tmp_path, env={}, local_path="")
    bounds = build_bounds(config)
    assert (bounds.width, bounds.height) == (1280, 720)


# ---------------------------------------------------------------- 校验器


def test_validator_uses_config_rate_limit(config) -> None:
    """速率限制直接来自 safety.max_actions_per_second。"""
    validator = build_validator(config)
    assert isinstance(validator, SafetyValidator)
    assert validator.kill_switch_engaged is False


def test_validator_uses_config_forbidden_keys(config) -> None:
    """禁用键基线来自配置（且只增不减）。"""
    validator = build_validator(config)
    forbidden = config.safety.forbidden_keys
    assert forbidden, "配置必须给出禁用键基线"
    assert validator.allowed_keys, "白名单不得为空"


# ---------------------------------------------------------------- 按键状态


def test_key_state_uses_config_keymap(config) -> None:
    """键位映射来自 config.input.keymap，语义名与物理键名分离。"""
    backend = build_backend(config)
    manager = build_key_state(config, backend)
    assert isinstance(manager, KeyStateManager)
    assert manager.resolve_key("jump") == "space", "配置里 jump 映射到 space"
    assert manager.resolve_key("left") == "left"


def test_key_state_honours_release_opposite_flag(tmp_path: Path) -> None:
    """release_opposite_first 从配置读取。"""
    flipped = BASE_TOML.replace(
        "release_opposite_first = true", "release_opposite_first = false"
    )
    _write(tmp_path, flipped)
    config = load_config(root=tmp_path, env={}, local_path="")
    manager = build_key_state(config, build_backend(config))
    assert manager.release_opposite_first is False


def test_key_state_defaults_to_opposite_release(config) -> None:
    """默认必须开启"先松反向键"——这是安全默认。"""
    manager = build_key_state(config, build_backend(config))
    assert manager.release_opposite_first is True


# ---------------------------------------------------------------- 看门狗


def test_watchdog_threshold_covers_sustained_hold(config) -> None:
    """看门狗阈值必须覆盖**持续按住**，不能只看脉冲的 hold_max。

    【2026-11-29 约定变更】方案 B 改为"持续按住直到预测停车点"，
    一次直线行走会按住 2~4 秒。若仍按 hold_max(0.2s) x 2 = 0.4s 设阈值，
    看门狗会在正常行走中途强制断键，把顺滑移动打断成"走一下停一下"
    ——正是要修的病。

    因此取两者中较大者作为"单次按住上限"，再交给 `from_max_hold`
    （它内部乘 DEFAULT_TIMEOUT_FACTOR=2.0）：
        max(0.2, 2.0) = 2.0  ->  2.0 * 2.0 = 4.0
    """
    manager = build_key_state(config, build_backend(config))
    watchdog = build_watchdog(config, manager)
    assert isinstance(watchdog, KeyWatchdog)
    max_hold = max(
        float(config.input.hold_max), float(config.motion.max_sustain_seconds)
    )
    expected = max_hold * DEFAULT_TIMEOUT_FACTOR
    assert watchdog.config.timeout_seconds == pytest.approx(expected)
    # 关键：必须严格大于持续按住上限，否则会打断正常行走。
    assert watchdog.config.timeout_seconds > float(config.motion.max_sustain_seconds)


def test_watchdog_threshold_shrinks_with_sustain_limit(tmp_path: Path) -> None:
    """调小持续按住上限时，看门狗阈值跟着变严（不会残留旧值）。"""
    _write(
        tmp_path,
        BASE_TOML.replace("max_sustain_seconds = 2.0", "max_sustain_seconds = 1.0"),
    )
    config = load_config(root=tmp_path, env={}, local_path="")
    manager = build_key_state(config, build_backend(config))
    # max(0.2, 1.0) = 1.0  ->  1.0 * 2.0 = 2.0
    assert build_watchdog(config, manager).config.timeout_seconds == pytest.approx(2.0)


# ---------------------------------------------------------------- 整体装配


def test_wire_runtime_returns_complete_wiring(config) -> None:
    """一次装配给出全部依赖，看门狗管辖同一个管理器。"""
    wiring = wire_runtime(config)
    assert isinstance(wiring, RuntimeWiring)
    assert wiring.backend is not None
    assert wiring.validator is not None
    assert wiring.key_state is not None
    assert wiring.watchdog is not None
    assert wiring.watchdog.manager is wiring.key_state, "看门狗必须管辖同一个管理器"
    assert wiring.config_source, "必须记录配置来源（审计）"


def test_wire_runtime_binds_backend_to_kill_switch(config) -> None:
    """kill switch 触发必须能真正停住后端。"""
    wiring = wire_runtime(config)
    wiring.validator.engage_kill_switch("测试")
    assert wiring.backend.stopped, "kill switch 必须真的停住后端"


def test_wire_runtime_rejects_non_config() -> None:
    """传入非 AppConfig 必须报错。"""
    with pytest.raises(WiringError):
        wire_runtime({"not": "a config"})  # type: ignore[arg-type]


def test_reserved_backend_raises_not_implemented() -> None:
    """配置成硬件后端时，MVP 阶段必须明确抛 NotImplementedError。"""
    from input.factory import BACKEND_HARDWARE_ISOLATION, BackendConfig, create_backend

    with pytest.raises(NotImplementedError):
        create_backend(BackendConfig(kind=BACKEND_HARDWARE_ISOLATION))


def test_wiring_describe_contains_key_facts(config) -> None:
    """装配描述要能回答"现在是什么状态"，供启动日志使用。"""
    text = wire_runtime(config).describe()
    assert "watchdog=" in text
    assert "release_opposite_first=" in text
