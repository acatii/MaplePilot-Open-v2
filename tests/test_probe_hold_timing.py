"""探针按住时长必须与看门狗阈值一致（2026-11-28 真机误报回归）。

事故
====

老板跑 `--scene jump_down`，下跳成功（26.99px），但看门狗日志报：

    强制释放卡键 down 已按住 0.802s

这条日志看起来像"防卡死机制生效"，实际是**误报**：

- 看门狗阈值 = `2 × hold_max = 2 × 0.2 = 0.4s`；
- 探针当时硬编码按住 `0.45s`；
- `0.45 > 0.4`，所以**每次**都会触发。

键根本没有卡住，是探针按得比生产配置的阈值更久。
更糟的是：如果看门狗在下跳中途释放了 down，
`Down + Alt` 组合就会被打断，测试结论可能是假的。

所以探针的按住时长必须**从配置推导**，不能写死。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    path = ROOT / "scripts" / "down_key_probe.py"
    spec = importlib.util.spec_from_file_location("probe_hold", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_probe_hold_does_not_trigger_watchdog(probe) -> None:
    """**核心**：探针按住时长必须低于看门狗阈值，否则必然误报。"""
    from core.config import load_config
    from input.backend import ScreenBounds
    from loop.wiring import wire_runtime

    config = load_config(root=ROOT, env={}, local_path="")
    hold = probe.resolve_hold(config)
    wiring = wire_runtime(config, bounds=ScreenBounds(width=1920, height=1080))
    timeout = wiring.watchdog.config.timeout_seconds

    assert hold < timeout, (
        f"探针按住 {hold}s 但看门狗阈值只有 {timeout}s；"
        "会触发误报，甚至在下跳中途打断 Down+Alt 组合"
    )


def test_probe_hold_follows_config(probe) -> None:
    """按住时长来自配置的 hold_max，不是写死的常数。"""
    from core.config import load_config

    config = load_config(root=ROOT, env={}, local_path="")
    assert probe.resolve_hold(config) == pytest.approx(float(config.input.hold_max))


def test_no_hardcoded_hold_constant(probe) -> None:
    """模块里不得再有写死秒数的 HOLD_SECONDS 常量。"""
    assert not hasattr(probe, "HOLD_SECONDS"), (
        "HOLD_SECONDS 已废弃；写死按住时长会导致看门狗误报"
    )


def test_resolved_steps_use_config_hold(probe) -> None:
    """场景步骤里的占位时长应被解析成实际秒数。"""
    from core.config import load_config

    config = load_config(root=ROOT, env={}, local_path="")
    hold = probe.resolve_hold(config)
    steps = probe._resolve_steps(probe.SCENES["walk"], hold)
    for _keys, step_hold, _release in steps:
        assert step_hold == pytest.approx(hold)
        assert step_hold > 0


def test_all_scenes_resolve_to_finite_hold(probe) -> None:
    """所有场景都必须解析出正数时长，不能残留 None。"""
    from core.config import load_config

    config = load_config(root=ROOT, env={}, local_path="")
    hold = probe.resolve_hold(config)
    for name, scene in probe.SCENES.items():
        steps = probe._resolve_steps(scene, hold)
        for _keys, step_hold, _release in steps:
            assert isinstance(step_hold, float), f"{name} 解析出非浮点时长"
            assert step_hold > 0, f"{name} 解析出非正时长"
