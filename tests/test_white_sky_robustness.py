"""白框检测的抗干扰回归：白云/雪地不能骗走边框（2026-11-29 真机事故）。

## 事故经过

老板真机测试发现「dry-run 能认出白框，正式跑却报找不到白框」。
排查后**不是** dry-run 与正式跑的差异——两条路径走同一个 locator，
而是**换了一张地图**：新地图小地图上方是白云天空。

## 根因

白云同样满足纯白掩码（V>=245, S<=30），在 y=0~7 形成 138~147px 的
"白横线"。`_merge_indices(merge_gap=4)` 把它们与真正的边框 y=9
合并成一组 [0..26]，于是 top 被取成 0，框高算错，
候选全部被 min_side/aspect 否决，最终报"找不到小地图白框"。

实测区分特征：

    y=0..7   白云   run=138~147
    y=9      真边框 run=214   <- 最长
    x=9      真边框 run=140（白云区只有 40~72）

## 修复

组内取 run 最长的索引，而不是组首。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from perception.self_locator import _merge_indices, find_white_frame

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURE = FIXTURE_DIR / "minimap_20261128.png"


def _make_frame(*, sky_white: bool) -> np.ndarray:
    """合成一帧：小地图白框 + 可选的白云天空。

    小地图框在 (9,9) 220x133，内部深色画布在 y=80..124。
    """
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 背景：深色地面（避免背景本身是白的）。
    img[:, :] = (60, 60, 60)
    if sky_white:
        # 白云：顶部 0~7 行铺满近白色。
        img[0:8, :, :] = (250, 250, 250)
    # 小地图外框（白）。
    img[9:142, 9:229] = (255, 255, 255)
    # 内部：上白下深（模拟标题栏 + 画布）。
    img[10:79, 10:228] = (240, 240, 240)
    img[80:125, 10:228] = (55, 55, 55)
    img[125:141, 10:228] = (235, 235, 235)
    return img


def test_detects_frame_without_sky() -> None:
    """基线：没有白云时能正常检测。"""
    c = find_white_frame(_make_frame(sky_white=False))
    assert c is not None, "干净背景都检测不到，说明基线就坏了"
    assert abs(c.left - 9) <= 2
    assert abs(c.top - 9) <= 2


def test_detects_frame_with_white_sky() -> None:
    """**核心回归**：上方有白云时仍必须命中真边框。

    这是 2026-11-29 真机事故的直接复现。修复前这里返回 None，
    因为白云把 y=9 的边框吞进了 [0..26] 合并组。
    """
    c = find_white_frame(_make_frame(sky_white=True))
    assert c is not None, "白云天空下检测失败——组内择优逻辑可能回退了"
    assert abs(c.top - 9) <= 2, (
        f"top={c.top}，应约 9；取到 0 说明又被白云骗走了"
    )


def test_white_sky_does_not_shrink_frame() -> None:
    """白云不能让框高算错。"""
    clean = find_white_frame(_make_frame(sky_white=False))
    sky = find_white_frame(_make_frame(sky_white=True))
    assert clean is not None and sky is not None
    assert abs(clean.height - sky.height) <= 3, (
        f"有云/无云框高不一致：{clean.height} vs {sky.height}"
    )


def test_merge_indices_still_merges_adjacent() -> None:
    """_merge_indices 本身的行为不变（仍按 gap 合并）。"""
    assert _merge_indices([1, 2, 3], 4) == [[1, 2, 3]]
    assert _merge_indices([1, 10], 4) == [[1], [10]]
    assert _merge_indices([], 4) == []


def test_real_fixture_still_detected() -> None:
    """真机截图（建筑背景）必须仍然正常。"""
    pytest.importorskip("cv2")
    pil = pytest.importorskip("PIL.Image")
    img = np.array(pil.open(FIXTURE).convert("RGB"))
    c = find_white_frame(img)
    assert c is not None
    assert abs(c.left - 9) <= 3
    assert abs(c.top - 9) <= 3


def test_blank_white_frame_rejected() -> None:
    """纯白画面仍必须被拒绝（防误检）。"""
    white = np.full((600, 800, 3), 255, dtype=np.uint8)
    assert find_white_frame(white) is None

def test_real_white_sky_frame_detected() -> None:
    """**真机事故帧**：白云天空下必须命中 (9,9) 220x134。

    这是 2026-11-29 老板真机报障的原始截图（YOUR_CLIENT_TITLE 新加坡地图，
    小地图正上方是白云）。修复前这里返回 None，报
    "第一层未能锁定小地图白色 UI 边框"。

    与合成测试的区别：这是**真实像素**，包含云的真实灰度分布、
    抗锯齿边缘、以及框内真实的标题栏/信息面板结构。
    """
    fixture = FIXTURE_DIR / "minimap_white_sky_20261129.npz"
    if not fixture.is_file():
        pytest.skip("缺少真机白云帧 fixture")
    img = np.load(fixture)["rgb"]
    c = find_white_frame(img)
    assert c is not None, "真机白云帧检测失败——组内择优逻辑回退了"
    assert abs(c.top - 9) <= 2, f"top={c.top}，应约 9"
    assert abs(c.left - 9) <= 2, f"left={c.left}，应约 9"
    assert abs(c.width - 220) <= 4, f"width={c.width}，应约 220"
    assert abs(c.height - 134) <= 4, f"height={c.height}，应约 134"


def test_white_sky_frame_pipeline_locks_content() -> None:
    """真机白云帧走完整 pipeline，内容区必须落在画布带上。"""
    fixture = FIXTURE_DIR / "minimap_white_sky_20261129.npz"
    if not fixture.is_file():
        pytest.skip("缺少真机白云帧 fixture")
    from capture.provider import Frame
    from perception.self_locator import MinimapPipeline

    img = np.load(fixture)["rgb"]
    lock = MinimapPipeline().lock(
        Frame(data=img, source="fixture", captured_at=0.0)
    )
    assert lock.content.width > 150
    assert lock.content.height > 30
    # 本帧是新鲜锁定的，不是沿用上一帧（沿用时说明检测失败了）。
    assert not lock.reused_previous
