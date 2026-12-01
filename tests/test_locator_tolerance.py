"""容错判据 + 定位器诊断的回归测试（真实客户端 36 候选全灭事件的产物）。

背景
====
在真实客户端跑 --dry-run 时报「没有任何候选矩形通过相对量校验（候选数 36）」。
合成帧上四条边都干干净净，判据可以卡死；真实 UI 上任务框/血条会压住一条边，
内部建筑与文字会污染外圈采样。这个文件把「容错」的行为边界钉死：

- 真小地图被遮挡一条边 -> 仍必须定位成功（容错的**目的**）；
- 假矩形（只有一两条边）-> 仍必须被否决（容错的**边界**）；
- 纯色帧 / 噪点帧 -> 仍必须抛错（硬约束：低置信绝不返回位置）；
- 诊断入口 -> 必须在不改变定位结果的前提下，把每个候选的淘汰原因带出来。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from capture.provider import Frame
from perception.self_locator import (
    BORDER_CONTRAST_SLACK,
    BORDER_UNIFORMITY_SLACK,
    MAX_OCCLUDED_SIDES,
    MIN_BORDER_CONTRAST,
    MIN_BORDER_UNIFORMITY,
    MIN_RING_ENERGY,
    OCCLUDED_RING_ENERGY_FACTOR,
    LocatorDiagnosis,
    MinimapFrameLocator,
    MinimapFrameNotFound,
    SelfLocator,
    SelfLocatorError,
    _gray_and_gradients,
    _metrics_confidence,
    _metrics_pass,
    _metrics_pass_strict,
    _metrics_reject_reason,
    _rect_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DEBUG_RENDERER_PATH = ROOT / "scripts" / "locator_debug.py"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MINIMAP_SIDE = 200
MINIMAP_LEFT = 400
MINIMAP_TOP = 20
BORDER_PX = 4
OUTER_BGR = (20, 20, 20)
INNER_BGR = (46, 78, 120)
BORDER_GRAY = 150
#: 本文件测的是**外框定位**，标记只是"小地图内部一个亮块"，颜色不影响外框判定。
#: 角色标记**真实颜色**（黄色）见 ROLE_MARKER_RGB，只有需要跑 SelfLocator 的用例才用。
MARKER_RGB = (140, 253, 253)
#: 真实角色标记颜色：黄色（RGB2HSV H≈28.4），供 SelfLocator 用例使用。
ROLE_MARKER_RGB = (230, 220, 40)
#: 模拟"任务框压在 UI 上"的颜色：一块与边框/背景都不同的纯色。
TASK_FRAME_BGR = (70, 70, 70)
#: 遮挡块向小地图外侧多盖几个像素，确保边框外沿的梯度也消失。
OCCLUSION_MARGIN = 12
ROI_TOL = 3


def _fill_disk(patch: np.ndarray, center_x: int, center_y: int, radius: int, color) -> None:
    """在 patch 上画一个实心圆（避免依赖 cv2）。"""
    height, width = int(patch.shape[0]), int(patch.shape[1])
    for dy in range(-radius, radius + 1):
        y = center_y + dy
        if not 0 <= y < height:
            continue
        span = int((radius * radius - dy * dy) ** 0.5)
        x0 = max(0, center_x - span)
        x1 = min(width, center_x + span + 1)
        if x1 > x0:
            patch[y, x0:x1] = color


def _make_frame(
    *,
    occlude_top: bool = False,
    occlude_corner: bool = False,
    texture: bool = False,
    marker: tuple[int, int] | None = (60, 120),
    marker_bgr: tuple[int, int, int] = MARKER_RGB,
    seed: int = 0,
) -> Frame:
    """造一帧带小地图边框的合成图。

    occlude_top：用内部色盖掉顶部边框（模拟任务框压边）。
    occlude_corner：再盖掉右上角一块（模拟血条/按钮）。
    texture：在小地图内部画建筑方块与圆点（模拟真实地图纹理）。
    """
    rng = np.random.default_rng(seed)
    image = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), OUTER_BGR, dtype=np.uint8)
    image[MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE, MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE] = (
        INNER_BGR
    )
    region = image[
        MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE, MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE
    ]
    noise = rng.integers(-6, 7, region.shape, dtype=np.int16)
    region[:] = np.clip(region.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if texture:
        for index, (bx, by) in enumerate(
            ((30, 40), (70, 40), (110, 40), (150, 40), (30, 80), (70, 80), (110, 80), (150, 80))
        ):
            shade = 90 if index % 2 else 210
            region[by : by + 14, bx : bx + 14] = (shade, shade, shade)
        for center_x, center_y in ((50, 140), (100, 150), (150, 130)):
            _fill_disk(region, center_x, center_y, 6, (200, 200, 200))
    if marker is not None:
        _fill_disk(region, marker[0], marker[1], 5, marker_bgr)
    # 四条边框
    image[MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE, MINIMAP_LEFT : MINIMAP_LEFT + BORDER_PX] = (
        BORDER_GRAY
    )
    image[
        MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE,
        MINIMAP_LEFT + MINIMAP_SIDE - BORDER_PX : MINIMAP_LEFT + MINIMAP_SIDE,
    ] = BORDER_GRAY
    image[MINIMAP_TOP : MINIMAP_TOP + BORDER_PX, MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE] = (
        BORDER_GRAY
    )
    image[
        MINIMAP_TOP + MINIMAP_SIDE - BORDER_PX : MINIMAP_TOP + MINIMAP_SIDE,
        MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE,
    ] = BORDER_GRAY
    # 遮挡必须**连边框外侧一起**盖住：只把边框换成内部色的话，边框外沿与
    # 背景之间仍然存在一条强梯度，"被遮挡"就没被真正模拟出来。
    if occlude_top:
        image[
            MINIMAP_TOP - OCCLUSION_MARGIN : MINIMAP_TOP + BORDER_PX + 2,
            MINIMAP_LEFT - OCCLUSION_MARGIN : MINIMAP_LEFT + MINIMAP_SIDE + OCCLUSION_MARGIN,
        ] = TASK_FRAME_BGR
    if occlude_corner:
        image[
            MINIMAP_TOP - OCCLUSION_MARGIN : MINIMAP_TOP + 40,
            MINIMAP_LEFT + MINIMAP_SIDE - 60 : MINIMAP_LEFT + MINIMAP_SIDE + OCCLUSION_MARGIN,
        ] = TASK_FRAME_BGR
    return Frame(data=image, source="mock", captured_at=0.0)


def _metrics_of(frame: Frame, *, left: int = MINIMAP_LEFT, top: int = MINIMAP_TOP,
                side: int = MINIMAP_SIDE):
    """算指定矩形的指标（默认就是真值矩形）。"""
    gray, grad, raw = _gray_and_gradients(frame.data)
    return _rect_metrics(
        gray, grad, left, top, side, side, frame_short=FRAME_HEIGHT, raw_grad=raw
    )


def _load_renderer() -> ModuleType:
    """按路径加载 scripts/locator_debug.py（scripts/ 不是包）。"""
    spec = importlib.util.spec_from_file_location("locator_debug_for_test", DEBUG_RENDERER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------ 容错判据：应当放行


def test_tolerance_constants_are_conservative() -> None:
    """容错参数本身必须是"保守的"——只允许一条边失效，且不降低单边门槛。"""
    assert MAX_OCCLUDED_SIDES == 1
    assert OCCLUDED_RING_ENERGY_FACTOR >= 1.0
    assert 0.0 < BORDER_UNIFORMITY_SLACK < MIN_BORDER_UNIFORMITY
    assert 0.0 < BORDER_CONTRAST_SLACK < MIN_BORDER_CONTRAST


def test_full_border_rect_passes_strict_judgement() -> None:
    """四条边齐全的矩形必须走**严格**判据（不是容错判据）。"""
    metrics = _metrics_of(_make_frame())
    assert metrics is not None
    assert _metrics_pass_strict(metrics) is True
    assert _metrics_pass(metrics) is True
    assert _metrics_reject_reason(metrics) == "（通过）"


def test_occluded_top_border_still_passes() -> None:
    """顶部边框被任务框盖住时，容错判据必须放行（这是本次修复的核心场景）。"""
    metrics = _metrics_of(_make_frame(occlude_top=True))
    assert metrics is not None
    # 顶部那条边确实塌了……
    assert metrics.ring_energy < MIN_RING_ENERGY
    assert _metrics_pass_strict(metrics) is False
    # ……但三条边的通道仍然成立。
    assert metrics.ring_energy_third >= MIN_RING_ENERGY * OCCLUDED_RING_ENERGY_FACTOR
    assert _metrics_pass(metrics) is True


def test_occluded_border_with_texture_still_passes() -> None:
    """遮挡 + 内部纹理（最接近真实客户端的组合）仍必须放行。"""
    metrics = _metrics_of(_make_frame(occlude_top=True, texture=True))
    assert metrics is not None
    assert _metrics_pass(metrics) is True


def test_occluded_corner_still_passes() -> None:
    """右上角被血条压住时仍必须放行。"""
    metrics = _metrics_of(_make_frame(occlude_corner=True))
    assert metrics is not None
    assert _metrics_pass(metrics) is True


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_locator_finds_minimap_when_border_occluded(seed: int) -> None:
    """端到端：边框被遮挡时仍必须定位到正确 ROI（容错的最终目的）。"""
    frame = _make_frame(occlude_top=True, texture=True, seed=seed)
    roi = MinimapFrameLocator().locate(frame)
    assert abs(roi.left - MINIMAP_LEFT) <= ROI_TOL
    assert abs(roi.top - MINIMAP_TOP) <= ROI_TOL
    assert abs(roi.width - MINIMAP_SIDE) <= ROI_TOL
    assert abs(roi.height - MINIMAP_SIDE) <= ROI_TOL


def test_locator_finds_minimap_when_border_and_corner_occluded() -> None:
    """边框 + 角落同时被遮挡，仍必须定位成功。"""
    roi = MinimapFrameLocator().locate(_make_frame(occlude_top=True, occlude_corner=True))
    assert abs(roi.left - MINIMAP_LEFT) <= ROI_TOL
    assert abs(roi.top - MINIMAP_TOP) <= ROI_TOL


# ------------------------------------------------------------ 容错判据：必须否决


def test_fake_rect_with_only_one_edge_is_rejected() -> None:
    """只有一条边有梯度能量的假矩形必须被否决。

    这是容错最容易失控的地方：如果用"三条最强边的**均值**"当门槛，
    0/0/0/212 的均值是 70，远超门槛 18，于是"一条边"就能冒充小地图。
    门槛必须卡在**第三条边**上。
    """
    frame = _make_frame()
    gray, grad, raw = _gray_and_gradients(frame.data)
    # 只有左边贴着真边框的一条窄矩形：能量集中在一条边上。
    metrics = _rect_metrics(
        gray, grad, MINIMAP_LEFT, MINIMAP_TOP + 60, 120, 120, frame_short=FRAME_HEIGHT,
        raw_grad=raw,
    )
    assert metrics is not None
    assert _metrics_pass(metrics) is False


def test_fake_rect_inside_textured_minimap_is_rejected() -> None:
    """小地图内部的子矩形（内部纹理丰富）必须被否决——容错不得放进假矩形。"""
    metrics = _metrics_of(
        _make_frame(texture=True),
        left=MINIMAP_LEFT + 20,
        top=MINIMAP_TOP + 20,
        side=MINIMAP_SIDE - 40,
    )
    assert metrics is not None
    assert _metrics_pass(metrics) is False


def test_noise_only_frame_rect_is_rejected() -> None:
    """整帧噪点里的随机矩形必须被否决。"""
    rng = np.random.default_rng(5)
    frame = Frame(
        data=rng.integers(0, 256, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    metrics = _metrics_of(frame, left=100, top=100, side=200)
    assert metrics is not None
    assert _metrics_pass(metrics) is False


def test_locator_raises_on_uniform_frame_after_relaxation() -> None:
    """纯色帧仍必须抛错：容错不是"什么都能过"。"""
    frame = Frame(
        data=np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 20, dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    with pytest.raises(MinimapFrameNotFound):
        MinimapFrameLocator().locate(frame)


def test_locator_raises_on_noise_only_frame_after_relaxation() -> None:
    """纯噪点帧仍必须抛错。"""
    rng = np.random.default_rng(11)
    frame = Frame(
        data=rng.integers(0, 256, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    with pytest.raises(MinimapFrameNotFound):
        MinimapFrameLocator().locate(frame)


def test_low_confidence_never_returns_position() -> None:
    """硬约束 5 的复核：即便容错放行，低置信阈值下也不许返回位置。"""
    frame = _make_frame(occlude_top=True)
    locator = SelfLocator(min_confidence=0.999)
    with pytest.raises(SelfLocatorError):
        locator.locate(frame)


# ------------------------------------------------------------ 严格 vs 容错：排序


def test_strict_candidate_beats_tolerant_one() -> None:
    """严格通过的候选必须优先于容错通过的候选（容错只是退路）。

    否则一个内缩几像素的假矩形会因为置信度略高而挤掉真正的边框。
    """
    frame = _make_frame()
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    assert diagnosis.selected is not None
    assert abs(diagnosis.selected.left - MINIMAP_LEFT) <= ROI_TOL
    assert abs(diagnosis.selected.width - MINIMAP_SIDE) <= ROI_TOL


def test_confidence_is_faithful_to_strict_metrics() -> None:
    """置信度默认只看四边齐全的指标，不能被 top3 通道抬高。"""
    metrics = _metrics_of(_make_frame(occlude_top=True))
    assert metrics is not None
    strict_confidence = _metrics_confidence(metrics)
    tolerant_confidence = _metrics_confidence(metrics, tolerant=True)
    # 被遮挡的矩形：容错口径的分数更高（它确实"三条边很好"），
    # 但严格口径必须如实反映"有一条边塌了"。
    assert tolerant_confidence > strict_confidence


# ------------------------------------------------------------ 诊断入口


def test_diagnose_returns_same_result_as_locate() -> None:
    """诊断入口不得改变定位结果（它只是多带信息）。"""
    frame = _make_frame()
    locator = MinimapFrameLocator()
    roi = locator.locate(frame)
    diagnosis = locator.diagnose(frame.data)
    assert diagnosis.selected is not None
    assert diagnosis.selected.left == roi.left
    assert diagnosis.selected.top == roi.top
    assert diagnosis.selected.width == roi.width
    assert diagnosis.selected.height == roi.height


def test_diagnose_keeps_rejected_candidates() -> None:
    """定位失败时也必须拿到全部候选（含被淘汰的），这正是调试开关的价值。"""
    rng = np.random.default_rng(7)
    frame = Frame(
        data=rng.integers(0, 256, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    assert isinstance(diagnosis, LocatorDiagnosis)
    assert diagnosis.selected is None
    assert diagnosis.passed_count == 0
    assert len(diagnosis.candidates) > 0
    assert len(diagnosis.rejected) == len(diagnosis.candidates)
    # 每个被淘汰的候选都必须有非空原因。
    assert all(item.reason and item.reason != "（通过）" for item in diagnosis.rejected)


def test_diagnosis_reason_histogram_sums_to_rejected_count() -> None:
    """淘汰原因直方图的计数之和必须等于被淘汰候选数。"""
    frame = _make_frame(occlude_top=True, texture=True)
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    histogram = diagnosis.reason_histogram()
    assert sum(histogram.values()) == len(diagnosis.rejected)
    # 直方图按数量降序。
    counts = list(histogram.values())
    assert counts == sorted(counts, reverse=True)


def test_diagnosis_str_is_readable() -> None:
    """诊断对象的字符串形式必须能直接打印（含帧尺寸与候选数）。"""
    diagnosis = MinimapFrameLocator().diagnose(_make_frame().data)
    text = str(diagnosis)
    assert "LocatorDiagnosis" in text
    assert "candidates=" in text
    assert "passed=" in text


def test_self_locator_diagnose_minimap_does_not_raise() -> None:
    """SelfLocator.diagnose_minimap 在定位失败时也不得抛异常（调试路径必须稳）。"""
    rng = np.random.default_rng(13)
    frame = Frame(
        data=rng.integers(0, 256, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    diagnosis = SelfLocator().diagnose_minimap(frame)
    assert isinstance(diagnosis, LocatorDiagnosis)
    assert diagnosis.selected is None


def test_self_locator_diagnose_minimap_agrees_with_locate() -> None:
    """诊断成功时给出的矩形必须与 locate 一致（用真实的青色角色标记）。"""
    frame = _make_frame(marker_bgr=ROLE_MARKER_RGB)
    locator = SelfLocator()
    position = locator.locate(frame)
    diagnosis = locator.diagnose_minimap(frame)
    assert diagnosis.selected is not None
    assert diagnosis.selected.left == position.minimap.left
    assert diagnosis.selected.top == position.minimap.top


def test_failure_message_reports_top_reasons() -> None:
    """定位失败的错误信息必须带出主要淘汰原因，而不只是候选数量。"""
    rng = np.random.default_rng(17)
    frame = Frame(
        data=rng.integers(0, 256, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8),
        source="mock",
        captured_at=0.0,
    )
    with pytest.raises(MinimapFrameNotFound) as excinfo:
        MinimapFrameLocator().locate(frame)
    message = str(excinfo.value)
    assert "候选数" in message
    assert "主要淘汰原因" in message


# ------------------------------------------------------------ 调试图渲染


def test_render_candidates_does_not_mutate_frame() -> None:
    """渲染候选框图不得修改原始帧（否则诊断会污染截图）。"""
    renderer = _load_renderer()
    frame = _make_frame()
    original = frame.data.copy()
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    renderer.render_candidates(frame.data, diagnosis)
    assert np.array_equal(frame.data, original)


def test_render_candidates_draws_visible_pixels() -> None:
    """候选框图必须真的画出东西（否则调试开关形同虚设）。"""
    renderer = _load_renderer()
    frame = _make_frame()
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    canvas = renderer.render_candidates(frame.data, diagnosis)
    assert canvas.shape == frame.data.shape
    assert not np.array_equal(canvas, frame.data)


def test_save_debug_artifacts_writes_three_files() -> None:
    """调试图必须落盘三件套：原始帧 / 候选框图 / 文本报告。"""
    renderer = _load_renderer()
    frame = _make_frame()
    diagnosis = MinimapFrameLocator().diagnose(frame.data)
    out_dir = ROOT / ".tmp" / "test_locator_debug"
    artifacts = renderer.save_debug_artifacts(out_dir, frame.data, diagnosis, stem="t")
    assert set(artifacts) == {"frame", "candidates", "report"}
    for path in artifacts.values():
        assert path.is_file()
        assert path.stat().st_size > 0
    # PNG 魔数校验（证明写出来的是真 PNG，不是随便一段字节）。
    assert artifacts["frame"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert artifacts["candidates"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    report = artifacts["report"].read_text(encoding="utf-8")
    assert "候选总数" in report
    assert "结论" in report


def test_color_for_reason_covers_known_reasons() -> None:
    """每种已知淘汰原因都要有区分色（否则框图上分不清死因）。"""
    renderer = _load_renderer()
    reasons = [
        "第三条边能量 0.0 < 18.0（四边 0/0/0/212）",
        "第三条边能量比 1.66 < 1.80（四边 min=1.61）",
        "三条最好边均匀度 0.15 < 0.44",
        "三条最好边灰度差 0.005 < 0.070",
        "长宽比 2.50 > 1.8",
        "置信度 0.100 < 阈值 0.50",
        "矩形退化（过小或越界）",
    ]
    colors = {renderer.color_for_reason(reason) for reason in reasons}
    # 至少要有 6 种不同颜色（白色是未知原因兜底，不应被已知原因命中）。
    assert len(colors) >= 6
    assert (255, 255, 255) not in colors


def test_draw_rect_clips_out_of_bounds() -> None:
    """越界矩形必须被裁剪而不是抛异常（真实候选经常贴边）。"""
    renderer = _load_renderer()
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    renderer.draw_rect(canvas, -20, -20, 200, 200, (0, 255, 0), 1)
    assert canvas[0, 0].tolist() == [0, 255, 0]
    renderer.draw_rect(canvas, 500, 500, 10, 10, (0, 255, 0), 1)  # 完全越界：不抛即可
