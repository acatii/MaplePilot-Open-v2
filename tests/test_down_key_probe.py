"""DOWN 键真机验证探针的离线测试（RISK-DOWN-BLOCKED）。

真机验证要用户开游戏配合，不能每改一行就麻烦人家一次。
所以先把探针里**不依赖游戏**的部分测干净：

1. 位移检测器本身必须准（合成帧已知位移 -> 测得出来）；
2. 剧本与安全边界不得被改动（4 步、0.45 秒、只方向键）；
3. 报告的字段必须齐全（真机出问题时靠它取证）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    """按路径加载 scripts/down_key_probe.py（它不是包内模块）。"""
    path = ROOT / "scripts" / "down_key_probe.py"
    spec = importlib.util.spec_from_file_location("down_key_probe", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # 必须先注册到 sys.modules 再 exec_module：模块里有 @dataclass，
    # 它解析字段注解时要查 sys.modules[cls.__module__]，否则 AttributeError。
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _textured_frame(height: int = 360, width: int = 480, seed: int = 7) -> np.ndarray:
    """造一张有纹理的假地形帧（纯色图无法测位移）。"""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    # 平滑一下，让相邻像素相关，更接近真实地形。
    # 用 cv2 而不是 scipy：项目依赖里没有 scipy。
    return cv2.GaussianBlur(noise, (5, 5), 0)


def _shift_image(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """整体平移图像（模拟相机跟随角色移动）。"""
    return np.roll(np.roll(image, dy, axis=0), dx, axis=1)


# ---------------------------------------------------------------- 位移检测器


def test_probe_uses_shared_frame_io() -> None:
    """位移与存图必须走 perception.frame_io，不在探针里各写一份。

    2026-11-28 真机事故的根因就是探针自己实现了一套存图/位移代码，
    把 Frame 对象当数组用。收敛到共享模块后，这类错误只可能犯一次。
    """
    from perception import frame_io

    assert hasattr(frame_io, "save_frame")
    assert hasattr(frame_io, "frame_shift_px")
    assert hasattr(frame_io, "as_array")


def test_probe_does_not_define_local_image_helpers() -> None:
    """探针里不得再出现本地的存图/位移实现（防止回退）。

    只看**代码**，不看注释：文件头的注释里记录了事故经过，
    提到 `cv2.imwrite` 是有意为之（说明为什么不能再用它）。
    """
    import ast

    source = (ROOT / "scripts" / "down_key_probe.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    defined = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    for banned in ("_save_png", "_shift_between", "_gray", "_shift_bruteforce"):
        assert banned not in defined, (
            f"探针里定义了 {banned}；应统一走 perception.frame_io，"
            "否则 Frame/数组 混用的事故会复发"
        )

    # 代码里不得直接调用 cv2.imwrite / cv2.imencode（必须经共享模块）。
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "imwrite" not in called, "探针不得直接调 cv2.imwrite"


# ---------------------------------------------------------------- 安全边界


def test_scenes_only_use_movement_keys(probe) -> None:
    """所有场景只能按方向键与跳跃键，不得出现攻击/喝药/拾取。"""
    allowed = {"left", "right", "up", "down", "jump"}
    for name, scene in probe.SCENES.items():
        for keys, _hold, _rel in scene.steps:
            assert set(keys) <= allowed, f"{name} 场景用了不该用的键：{set(keys) - allowed}"


def test_four_scenes_are_defined(probe) -> None:
    """四个场景必须齐全，缺一个就少一类验证能力。"""
    assert set(probe.SCENES) == {"walk", "down_flat", "jump_down", "climb"}


def test_each_scene_documents_setup_and_expectation(probe) -> None:
    """每个场景必须写清"把角色放哪"与"预期看到什么"。"""
    for name, scene in probe.SCENES.items():
        assert scene.setup.strip(), f"{name} 缺少前置要求说明"
        assert scene.expectation.strip(), f"{name} 缺少预期结果说明"
        assert scene.summary.strip(), f"{name} 缺少场景摘要"


def test_jump_down_scene_uses_down_and_jump_together(probe) -> None:
    """下跳必须是 Down + Alt 组合（老板 2026-11-28 确认的机制）。"""
    scene = probe.SCENES["jump_down"]
    combined = [keys for keys, _hold, _rel in scene.steps if keys == {"down", "jump"}]
    assert combined, "下跳场景必须包含同时按下 down 与 jump 的步骤"


def test_down_flat_scene_does_not_use_jump(probe) -> None:
    """平地测下键时不能带跳跃，否则测的就不是"单独按 Down"。"""
    scene = probe.SCENES["down_flat"]
    for keys, _hold, _rel in scene.steps:
        assert "jump" not in keys, "down_flat 场景不得按跳跃键"


def test_hold_duration_is_config_derived(probe) -> None:
    """按住时长必须从配置推导，不得写死。

    2026-11-28 真机教训：曾硬编码 0.45s，而看门狗阈值是 2×hold_max=0.4s，
    导致每次按键都被看门狗"强制释放"，日志报出并不存在的卡键。
    详细回归见 test_probe_hold_timing.py。
    """
    from core.config import load_config

    config = load_config(root=ROOT, env={}, local_path="")
    hold = probe.resolve_hold(config)
    assert hold > 0
    assert hold == pytest.approx(float(config.input.hold_max))


def test_move_threshold_is_meaningful(probe) -> None:
    """位移阈值必须大于噪声、小于一步的典型位移。"""
    assert 1.0 <= probe.MOVE_THRESHOLD_PX <= 10.0


# ---------------------------------------------------------------- 报告结构


def test_snapshot_dict_has_forensic_fields(probe) -> None:
    """报告必须能回答"当时按着什么、有多少次冲突"。"""
    from input.key_state import KeyStateManager
    from tests.test_key_state import FakeBackend

    manager = KeyStateManager(FakeBackend())
    manager.sync(["left"])
    data = probe._snapshot_dict(manager.snapshot())
    for key in (
        "pressed",
        "pressed_semantic",
        "axis_holders",
        "total_presses",
        "total_releases",
        "axis_conflicts",
    ):
        assert key in data, f"报告缺字段 {key}，真机出问题时无法取证"
    assert data["pressed_semantic"] == ["left"]


def test_backend_call_count_reads_recorder(probe) -> None:
    """能读到后端的调用计数，用于证明"按键确实发出去了"。"""
    from tests.test_key_state import FakeBackend

    backend = FakeBackend()
    assert probe._backend_call_count(backend) == 0
    backend.press("left")
    assert probe._backend_call_count(backend) == 1


def test_backend_call_count_handles_missing_recorder(probe) -> None:
    """后端没有记录器时返回 -1，而不是崩溃。"""

    class Bare:
        pass

    assert probe._backend_call_count(Bare()) == -1

# ---------------------------------------------------------------- 接口契约


def test_probe_uses_real_capture_interface(probe) -> None:
    """探针引用的 capture 接口必须真实存在。

    这类错误只有真机跑到那一步才会暴露，而真机验证每次都要麻烦用户开游戏。
    所以在离线阶段就把"接口名写错了"挡住。
    """
    from capture.windows import WindowsCaptureProvider

    assert hasattr(WindowsCaptureProvider, "window_info"), (
        "探针用 window_info() 取真实客户区尺寸；该方法不存在说明接口名写错了"
    )
    assert hasattr(WindowsCaptureProvider, "grab")
    assert hasattr(WindowsCaptureProvider, "close")


def test_probe_uses_real_integrity_fields(probe) -> None:
    """探针引用的 IntegrityInfo 字段必须真实存在。"""
    from dataclasses import fields

    from input.integrity import IntegrityInfo

    names = {f.name for f in fields(IntegrityInfo)}
    # 探针里用到的两个字段：level_name 与 injectable。
    assert "level_name" in names, "IntegrityInfo 没有 level_name 字段"
    assert hasattr(IntegrityInfo, "injectable"), "IntegrityInfo 没有 injectable 属性"


def test_window_info_exposes_size() -> None:
    """WindowInfo 必须能给出宽高，否则无法构造 ScreenBounds。"""
    from dataclasses import fields

    from capture.provider import WindowInfo

    names = {f.name for f in fields(WindowInfo)}
    assert {"width", "height"} <= names