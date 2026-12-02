"""滚动补偿：方向、置信度过滤、噪声与撞墙判定（V4 工程门禁 1/2）。"""

from __future__ import annotations

import numpy as np
import pytest

from perception.scroll_compensator import ScrollCompensator


def _frames(dx_bg: int, dy_bg: int = 0, size: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """造一对「背景平移」的小地图帧。

    ``dx_bg`` 为背景平移量：负值 = 背景左移 = 角色向右走。
    实现上用更大画布的错位裁剪模拟平移，避免边缘出现重复纹理。
    """
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (size + 100, size + 100), dtype=np.uint8)
    origin = 50
    frame0 = base[origin : origin + size, origin : origin + size]
    shifted_x = origin - dx_bg
    shifted_y = origin - dy_bg
    frame1 = base[shifted_y : shifted_y + size, shifted_x : shifted_x + size]
    return frame0, frame1


def test_direction_and_displacement_match() -> None:
    """门禁 1：右走（背景左移）时真实位移必须为正且 = Δ黄点 − Δ背景。"""
    compensator = ScrollCompensator()
    frame0, frame1 = _frames(dx_bg=-5)

    assert compensator.update(frame0, dot=(60, 60)).reason == "baseline"
    sample = compensator.update(frame1, dot=(63, 60))  # 黄点右移 3px

    assert sample.accepted is True
    assert sample.bg_dx == pytest.approx(-5.0)
    assert sample.dot_dx == pytest.approx(3.0)
    # 写死公式：真实位移 = 3 - (-5) = 8，方向与位移完全一致。
    assert sample.real_dx == pytest.approx(8.0)
    assert sample.real_dx > 0.0
    assert compensator.offset[0] == pytest.approx(-5.0)


def test_low_confidence_frame_does_not_accumulate() -> None:
    """门禁 2：黑屏低置信度帧不得累加任何偏移，也不得污染基线。"""
    compensator = ScrollCompensator()
    frame0, frame1 = _frames(dx_bg=-4)
    compensator.update(frame0, dot=(60, 60))
    good = compensator.update(frame1, dot=(60, 60))
    assert good.accepted is True
    offset_after_good = compensator.offset

    black = np.zeros_like(frame1)
    bad = compensator.update(black, dot=(60, 60))

    assert bad.accepted is False
    assert bad.reason == "low_score"
    assert bad.bg_dx == 0.0 and bad.bg_dy == 0.0
    assert compensator.offset == offset_after_good, "低置信度帧绝不能让偏移漂移"

    # 基线没被污染：恢复正常帧后仍能接着补偿。
    frame2 = frame1.copy()
    recovered = compensator.update(frame2, dot=(60, 60))
    assert recovered.accepted is True
    assert compensator.offset == offset_after_good


def test_small_offset_is_zeroed_as_noise() -> None:
    """单帧偏移小于噪声阈值时归零，不累加。"""
    compensator = ScrollCompensator(noise_px=6.0)
    frame0, frame1 = _frames(dx_bg=-5)
    compensator.update(frame0, dot=(60, 60))
    sample = compensator.update(frame1, dot=(60, 60))

    assert sample.bg_dx == 0.0
    assert compensator.offset == (0.0, 0.0)


def test_stuck_requires_dot_and_background_both_still() -> None:
    """撞墙 = 黄点不动 **且** 背景不滚；只满足一条都不算。"""
    compensator = ScrollCompensator()
    frame0, frame1 = _frames(dx_bg=0)
    compensator.update(frame0, dot=(60, 60))
    still = compensator.update(frame1, dot=(60, 60))
    assert still.stuck is True

    scrolling = ScrollCompensator()
    move0, move1 = _frames(dx_bg=-5)
    scrolling.update(move0, dot=(60, 60))
    moving = scrolling.update(move1, dot=(60, 60))  # 黄点没动，但背景在滚
    assert moving.stuck is False
    assert moving.real_dx == pytest.approx(5.0)


def test_dot_region_is_masked_before_matching() -> None:
    """黄点区域被 Mask 遮掉：黄点突变不应被当成背景平移。"""
    compensator = ScrollCompensator()
    frame0, frame1 = _frames(dx_bg=0)
    frame1 = frame1.copy()
    frame1[54:67, 54:67] = 255  # 中心黄点区域突变
    compensator.update(frame0, dot=(60, 60))
    sample = compensator.update(frame1, dot=(60, 60))

    assert sample.accepted is True
    assert sample.bg_dx == 0.0
    assert sample.bg_dy == 0.0
