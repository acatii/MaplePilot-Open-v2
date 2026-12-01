"""jump_down 场景键序的离线验证。

为什么不只测 dry-run
====================

下跳是**复合键**：Down 必须全程按住，Alt 在其间按下再松开。
如果每步之间都 sync([])，实际发出的键序就变成
"按 Down -> 松 Down -> 按 Down+Alt -> 松"，那不是下跳。

本测试用假后端跑完整场景，断言**真实的 press/release 序列**。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    path = ROOT / "scripts" / "down_key_probe.py"
    spec = importlib.util.spec_from_file_location("down_key_probe_scenes", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # 必须先注册到 sys.modules 再 exec_module：模块里有 @dataclass，
    # 它解析字段注解时要查 sys.modules[cls.__module__]，否则 AttributeError。
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_scene(probe, name, keymap):
    from input.backend import InputBackend, ScreenBounds
    from input.key_state import KeyStateManager

    class Fake(InputBackend):
        def __init__(self):
            super().__init__(ScreenBounds(1920, 1080))
            self.calls = []
            self.pressed = set()

        def press(self, k):
            n = self._check_key(k)
            self.calls.append(("press", n))
            self.pressed.add(n)

        def release(self, k):
            n = self._check_key(k)
            self.calls.append(("release", n))
            self.pressed.discard(n)

        def move(self, x, y):
            pass

        def click(self, x, y, button="left"):
            pass

        def stop(self):
            self._mark_stopped()

    backend = Fake()
    manager = KeyStateManager(backend, keymap=keymap, sleep=lambda s: None)
    scene = probe.SCENES[name]
    for keys, _hold, release_after in scene.steps:
        manager.sync(keys)
        if release_after:
            manager.sync([])
    return backend, manager


def test_jump_down_keeps_down_held_throughout(probe) -> None:
    """Down 必须全程按住，Alt 只在中间插入。"""
    backend, _ = _run_scene(probe, "jump_down", {"jump": "alt"})
    assert backend.calls == [
        ("press", "down"),
        ("press", "alt"),
        ("release", "alt"),
        ("release", "down"),
    ], f"下跳键序不对：{backend.calls}"


def test_jump_down_never_releases_down_mid_way(probe) -> None:
    """中途不得出现 release down——那会把下跳拆成两次独立动作。"""
    backend, _ = _run_scene(probe, "jump_down", {"jump": "alt"})
    down_presses = [i for i, c in enumerate(backend.calls) if c == ("press", "down")]
    down_releases = [i for i, c in enumerate(backend.calls) if c == ("release", "down")]
    assert len(down_presses) == 1, "Down 只应按一次（全程保持）"
    assert len(down_releases) == 1, "Down 只应松一次"
    assert down_releases[0] == len(backend.calls) - 1, "Down 必须是最后松开的键"


def test_walk_scene_releases_between_steps(probe) -> None:
    """walk 场景每步之间要松开，否则左右互斥会被掩盖。"""
    backend, _ = _run_scene(probe, "walk", {})
    assert backend.calls == [
        ("press", "right"),
        ("release", "right"),
        ("press", "left"),
        ("release", "left"),
    ]


def test_down_flat_scene_only_presses_down(probe) -> None:
    """down_flat 只按 Down，不得出现 Alt。"""
    backend, _ = _run_scene(probe, "down_flat", {"jump": "alt"})
    assert backend.calls == [("press", "down"), ("release", "down")]
    assert not any(c[1] == "alt" for c in backend.calls)


def test_climb_scene_uses_only_up(probe) -> None:
    """climb 场景只用 Up。"""
    backend, _ = _run_scene(probe, "climb", {})
    assert {c[1] for c in backend.calls} == {"up"}


def test_all_scenes_release_everything_at_end(probe) -> None:
    """任何场景结束后都不得残留按下的键。"""
    for name in probe.SCENES:
        _backend, manager = _run_scene(probe, name, {"jump": "alt"})
        manager.release_all()
        assert manager.snapshot().empty, f"{name} 场景结束后仍有键按着"


def test_jump_key_is_alt_in_default_config() -> None:
    """老板确认：YOUR_CLIENT_TITLE 的跳跃键是 ALT。配置必须是 alt。"""
    from core import load_config

    config = load_config(root=ROOT, env={}, local_path="")
    assert config.input.keymap["jump"] == "alt", (
        "跳跃键必须是 alt；写成 altleft 等变体在真机上可能不生效"
    )
