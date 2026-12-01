"""旧/新定位链路一致性测试（任务 B，fixture 进 CI）。

输入：tests/fixtures/canonical_124x85.npz（真实 canonical 录帧）。
断言：SelfLocator 与 LayeredSelfLocatorAdapter 的 (px, py)、minimap ROI、world 完全相等；
不断言 confidence / source（两套指标语义不同，设计上就不等）。

负样本：tests/fixtures/login_no_minimap.npz（登录界面，账号区已脱敏）。
新链路必须拒绝；旧链路已知有问题，只记录不强制。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capture.provider import Frame
from loop.layered_locator import LayeredSelfLocator, LayeredSelfLocatorAdapter
from perception.self_locator import MinimapFrameNotFound, SelfLocator
from spatial import AffineMinimapMapper, MinimapCalibration

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str) -> Frame:
    rgb = np.load(FIXTURES / f"{name}.npz")["rgb"]
    return Frame(data=np.ascontiguousarray(rgb, dtype=np.uint8), source="fixture", captured_at=0.0)


def _bbox(roi) -> tuple[int, int, int, int]:
    return (roi.left, roi.top, roi.width, roi.height)


def test_canonical_frame_two_chains_agree_exactly() -> None:
    """canonical 124x85 帧：两条链路的像素坐标、ROI、world 必须逐项相等。"""
    frame = _load("canonical_124x85")
    old = SelfLocator().locate(frame)
    new = LayeredSelfLocatorAdapter(LayeredSelfLocator()).locate(frame)

    assert (new.minimap_x, new.minimap_y) == (old.minimap_x, old.minimap_y)
    assert _bbox(new.minimap) == _bbox(old.minimap)
    assert (new.minimap_x, new.minimap_y) == (19.5, 28.5)

    mapper = AffineMinimapMapper(MinimapCalibration())
    assert mapper.to_world(*new.as_map_input()) == mapper.to_world(*old.as_map_input())


def test_login_frame_new_chain_rejects_old_chain_only_recorded() -> None:
    """登录界面：新链路必须抛异常；旧链路只记录（其误报是已知问题，不做强制断言）。"""
    frame = _load("login_no_minimap")

    legacy_result: object
    try:
        legacy_position = SelfLocator().locate(frame)
        legacy_result = (
            f"误报 pixel=({legacy_position.minimap_x:.2f}, {legacy_position.minimap_y:.2f}) "
            f"roi={_bbox(legacy_position.minimap)} confidence={legacy_position.confidence:.3f}"
        )
    except Exception as exc:  # noqa: BLE001 - 只记录旧链路行为，不强制
        legacy_result = f"失败：{type(exc).__name__}: {exc}"
    print(f"[旧链路在登录帧上的行为，仅记录] {legacy_result}")

    with pytest.raises(MinimapFrameNotFound):
        LayeredSelfLocatorAdapter(LayeredSelfLocator()).locate(frame)
