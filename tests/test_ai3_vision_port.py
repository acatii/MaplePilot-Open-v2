"""A 批次视觉重构测试：剥边框 + 六维评分 + 粘连切割（对标 AI3）。

这些能力移植自 AI3 `player_localization_standalone_withguide/src/vision/tracker.py`。
移植时必须改的两处：

1. **颜色通道**：AI3 全程 BGR，我们全程 RGB。所以剥边框只接收灰度图
   （与通道无关），六维评分用 `_rgb_to_hsv` 而非 `COLOR_BGR2HSV`。
2. **硬编码坐标**：AI3 用 `y∈[60,120]` 这类实测值，我们不能照抄——
   我们的客户区截图已修正，小地图在 y=9。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from perception.self_locator import (
    MAX_DOT_SIDE,
    MIN_DOT_SIDE,
    _refine_pure_dark_client_rect,
    _six_dim_dot_score,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "minimap_20261128.png"


def _load_gray():
    cv2 = pytest.importorskip("cv2")
    pil = pytest.importorskip("PIL.Image")
    img = np.array(pil.open(FIXTURE).convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def test_refine_peels_white_border() -> None:
    """剥边框必须能剥掉纯白描边。

    构造：深色画布外面包一圈 3px 纯白边框。
    剥完后左右各应让开 3px。
    """
    gray = np.full((60, 100), 60, dtype=np.uint8)  # 深色画布
    gray[:, :3] = 255   # 左白边
    gray[:, -3:] = 255  # 右白边
    gray[:3, :] = 255   # 上白边
    gray[-3:, :] = 255  # 下白边

    left, top, width, height = _refine_pure_dark_client_rect(gray, (0, 0, 100, 60))
    assert left >= 3, f"左侧白边没剥掉：left={left}"
    assert top >= 3, f"顶部白边没剥掉：top={top}"
    assert width <= 94, f"宽度没缩：{width}"
    assert height <= 54, f"高度没缩：{height}"


def test_refine_skips_dark_gap_between_borders() -> None:
    """**关键回归**：必须跳过"白-暗缝-白"结构。

    实测该客户端边框是「白(255) 暗缝(113) 白(255) 白(255)」；
    若一遇暗就停，会停在暗缝上，后面三列白边全被算进画布。
    """
    gray = np.full((60, 100), 60, dtype=np.uint8)
    gray[:, 0] = 255    # 白
    gray[:, 1] = 113    # 暗缝
    gray[:, 2:5] = 255  # 三列白
    left, _top, _w, _h = _refine_pure_dark_client_rect(gray, (0, 0, 100, 60))
    assert left >= 5, (
        f"没跳过暗缝：left={left}，应 >=5（暗缝后面还有 3 列白边）"
    )


def test_refine_keeps_uniform_dark_untouched() -> None:
    """纯深色画布不该被误剥（防止把地图内容当边框）。"""
    gray = np.full((60, 100), 60, dtype=np.uint8)
    box = (0, 0, 100, 60)
    assert _refine_pure_dark_client_rect(gray, box) == box


def test_refine_handles_out_of_bounds_box() -> None:
    """越界框不能抛 IndexError（游戏窗口缩放时会遇到）。"""
    gray = np.full((40, 40), 60, dtype=np.uint8)
    result = _refine_pure_dark_client_rect(gray, (30, 30, 100, 100))
    assert len(result) == 4
    left, top, width, height = result
    assert left >= 0 and top >= 0 and width > 0 and height > 0


def test_refine_on_real_screenshot() -> None:
    """真机截图：画布带左右应剥掉纯白描边。"""
    gray = _load_gray()
    # 实测画布带 (9,80,220,45)，四列均值 255（纯白描边）。
    left, top, width, height = _refine_pure_dark_client_rect(
        gray, (9, 80, 220, 45)
    )
    assert left > 9, f"左侧白边没剥掉：left={left}"
    assert left <= 16, f"剥过头了：left={left}"
    assert top == 80, f"顶部不该动：top={top}"


def test_six_dim_score_prefers_symmetric_dot() -> None:
    """对称的圆点得分应高于不对称的细长条。"""
    pytest.importorskip("cv2")
    from perception.self_locator import _rgb_to_hsv

    # 对称黄点：5x5 实心。
    dot = np.zeros((5, 5), dtype=np.uint8)
    dot[1:4, 1:4] = 1
    dot_rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    dot_rgb[dot.astype(bool)] = (238, 234, 4)
    dot_hsv = _rgb_to_hsv(dot_rgb)[dot.astype(bool)]
    dot_score = _six_dim_dot_score(
        dot.astype(bool), dot_rgb[dot.astype(bool)], dot_hsv,
        int(dot.sum()), 5, 5,
    )

    # 不对称细长条：7x3，只填对角线。
    bar = np.zeros((3, 7), dtype=np.uint8)
    for i in range(3):
        bar[i, i] = 1
    bar_rgb = np.zeros((3, 7, 3), dtype=np.uint8)
    bar_rgb[bar.astype(bool)] = (238, 234, 4)
    bar_hsv = _rgb_to_hsv(bar_rgb)[bar.astype(bool)]
    bar_score = _six_dim_dot_score(
        bar.astype(bool), bar_rgb[bar.astype(bool)], bar_hsv,
        int(bar.sum()), 7, 3,
    )

    assert dot_score > bar_score, (
        f"对称圆点({dot_score:.3f}) 应高于细长条({bar_score:.3f})"
    )


def test_six_dim_score_penalizes_extracted() -> None:
    """从粘连块切出的窗口要扣分（完整组件优先）。"""
    from perception.self_locator import _rgb_to_hsv

    blob = np.ones((5, 5), dtype=bool)
    rgb = np.full((5, 5, 3), (238, 234, 4), dtype=np.uint8)
    hsv = _rgb_to_hsv(rgb)[blob]

    full = _six_dim_dot_score(blob, rgb[blob], hsv, 25, 5, 5)
    cut = _six_dim_dot_score(blob, rgb[blob], hsv, 25, 5, 5, extracted=True)
    assert cut < full, "切出的窗口应扣分"
    assert abs((full - cut) - 0.08) < 1e-6, "扣分应为 0.08"


def test_dot_size_constants_sane() -> None:
    """黄点尺寸常量应覆盖实测的 4~7px。"""
    assert MIN_DOT_SIDE == 4
    assert MAX_DOT_SIDE == 7
    assert MIN_DOT_SIDE < MAX_DOT_SIDE
