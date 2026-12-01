"""端到端验证：用真实 Frame 对象走完探针的存图与位移路径。

老板真机崩溃的那条路径是：
    capture.grab() -> Frame 对象 -> (被当成数组) -> cv2.imwrite -> 崩

本测试用**真实 Frame 对象**重放这条路径，断言不再崩。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    path = ROOT / "scripts" / "down_key_probe.py"
    spec = importlib.util.spec_from_file_location("probe_e2e", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _textured_frame(height: int = 240, width: int = 320, dx: int = 0):
    """构造一张有纹理的 Frame（纯色图无法测位移）。"""
    from capture.provider import Frame

    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    data = cv2.GaussianBlur(noise, (5, 5), 0)
    if dx:
        data = np.roll(data, dx, axis=1)
    return Frame(data=data, source="mock", captured_at=0.0)


def test_probe_saves_real_frame_without_crashing(probe, tmp_path) -> None:
    """**事故回归**：探针的存图路径接受真实 Frame 对象。"""
    frame = _textured_frame()
    target = tmp_path / "00_baseline.png"
    assert probe.save_frame(frame, target) is True
    assert target.exists() and target.stat().st_size > 0


def test_probe_shift_accepts_real_frames(probe) -> None:
    """**事故回归**：探针的位移估计接受真实 Frame 对象。"""
    before = _textured_frame(dx=0)
    after = _textured_frame(dx=9)
    shift = probe.frame_shift_px(before, after)
    assert not np.isnan(shift), "真实 Frame 输入不该返回 nan"
    assert shift == pytest.approx(9.0, abs=2.5)


def test_probe_handles_failed_grab_gracefully(probe, tmp_path) -> None:
    """截图失败（返回 None）时，存图不崩、位移返回 nan。"""
    assert probe.save_frame(None, tmp_path / "x.png") is False
    assert np.isnan(probe.frame_shift_px(None, None))


def test_full_step_loop_survives_bad_frames(probe, tmp_path) -> None:
    """模拟探针主循环：即使每帧都无效，也不能抛异常。

    真机测试要用户开游戏配合，绝不能因为诊断代码崩掉整场测试。
    """
    prev = None
    for index in range(3):
        after = None  # 模拟 grab 连续失败
        shot = tmp_path / f"{index:02d}_x.png"
        saved = probe.save_frame(after, shot)
        shift = probe.frame_shift_px(prev, after)
        assert saved is False
        assert np.isnan(shift)
        prev = after
