"""perception/self_locator.py 单元测试：小地图外框定位 + 黄点检测 + 包边界。

全部使用 numpy 合成帧，不依赖网络、不依赖真实截图、不依赖真实客户端。

覆盖验收点：
- MinimapFrameLocator：默认帧定位到 (400,20,200x200) ±3px；边框灰度换 150/238/120 都成功
  （证明没有硬编码 BGR 常量）；小地图 140px / 260px、非正方形 220x180、内部有大量纹理时
  仍成功；帧内无小地图 / 纯色帧 / 过小帧一律显式抛错（绝不猜）；
- 注入 Template 时走模板匹配分支，source 为 minimap_frame_template；置信度不足时拒绝；
- SelfMarkerDetector：黄点相对坐标误差 ≤2px；换位置、换尺度仍准确；无黄点、只有棕黄底色、
  黄点落在小地图外都抛 SelfMarkerNotFound（A 的棕黄掩码不得把底色误判成黄点）；
- SelfLocator：输出 SelfPosition（confidence ∈ (0,1]、source 非空、相对坐标在 ROI 内）；
  低置信（min_confidence=0.99）一律抛 SelfLocatorError 子类（低置信绝不返回位置，硬约束 5）；
- 硬约束 3：frame_point() 带小地图偏移，as_map_input() 只给相对像素，不做 world 换算；
- 边界：模块不 import spatial/decision/loop/input/safety，源码不含 to_world 调用；
- perception 包导出按既有约定（常量 / 类 / 函数三段各自字母序）追加，且不重排已有导出。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import perception
from capture.provider import CaptureRoiError, Frame
from perception.self_locator import (
    DEFAULT_MIN_CONFIDENCE,
    MAX_ASPECT_RATIO,
    MIN_BORDER_CONTRAST,
    MIN_BORDER_UNIFORMITY,
    MIN_RING_ENERGY,
    MIN_RING_ENERGY_RATIO,
    SOURCE_MINIMAP_FRAME,
    SOURCE_MINIMAP_LINES,
    SOURCE_MINIMAP_TEMPLATE,
    SOURCE_SELF_MARKER,
    MinimapFrameLocator,
    MinimapFrameNotFound,
    MinimapRoi,
    SelfLocator,
    SelfLocatorError,
    SelfMarkerDetector,
    SelfMarkerNotFound,
    SelfPosition,
    _as_bgr_array,
    _brown_mask,
    _gray_and_gradient,
    _metrics_pass,
    _rect_metrics,
    _ring_template,
)
from perception.template import Template, TemplateMatcher

ROOT = Path(__file__).resolve().parents[1]
SELF_LOCATOR_PATH = ROOT / "perception" / "self_locator.py"
README_PATH = ROOT / "perception" / "README.md"

#: 合成帧尺寸（640x480，与实测分辨率一致）。
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
#: 小地图真值：边长 200px，左上角 (400, 20)。
MINIMAP_SIDE = 200
MINIMAP_LEFT = 400
MINIMAP_TOP = 20
#: 小地图边框厚度（4px 纯色）。
BORDER_PX = 4
#: 角色标记圆盘半径。
MARKER_RADIUS = 5
#: 各颜色真值（Frame 的通道契约是 RGB；历史 _BGR 后缀是通道混淆时代的命名，值为 (R,G,B)）。
OUTER_BGR = (20, 20, 20)
INNER_BGR = (46, 78, 120)
#: 角色标记**真实颜色**：黄色（RGB2HSV 下 H≈28.4、S≈211、V≈230；
#: 真实客户端实测 H≈29.4、S≈250、V≈238）。合成色取同色相。
MARKER_RGB = (230, 220, 40)
BROWN_BGR = (50, 105, 175)

#: 外框定位容差（像素）。HoughLinesP 组装矩形在真实/合成帧上实测抖动 ±3px。
ROI_TOL = 3
#: 黄点相对坐标容差（像素）。连通域质心实测抖动 ≤1px，留 2px 余量。
MARKER_TOL = 2

#: 内部纹理：8 块交替深浅方块 + 3 个浅色圆盘，用来证明「内部内容不干扰外框定位」。
TEXTURE_BLOCKS = (
    (30, 40),
    (70, 40),
    (110, 40),
    (150, 40),
    (30, 80),
    (70, 80),
    (110, 80),
    (150, 80),
)
TEXTURE_DISKS = ((50, 140), (100, 150), (150, 130))


def _fill_disk(
    patch: np.ndarray, center_x: int, center_y: int, radius: int, color: tuple[int, int, int]
) -> None:
    """在 BGR 图上画一个实心圆盘（纯 numpy，越界部分自动裁剪）。"""
    height, width = patch.shape[0], patch.shape[1]
    for offset_y in range(-radius, radius + 1):
        y = center_y + offset_y
        if not 0 <= y < height:
            continue
        span = int((radius * radius - offset_y * offset_y) ** 0.5)
        x_lo = max(0, center_x - span)
        x_hi = min(width, center_x + span + 1)
        if x_hi > x_lo:
            patch[y, x_lo:x_hi] = color


def _make_frame(
    *,
    border_gray: int = 150,
    size: tuple[int, int] = (MINIMAP_SIDE, MINIMAP_SIDE),
    left: int = MINIMAP_LEFT,
    top: int = MINIMAP_TOP,
    marker: tuple[int, int] | None = (60, 120),
    marker_abs: tuple[int, int] | None = None,
    brown: tuple[int, int, int, int] | None = None,
    texture: bool = False,
    noise_amp: int = 6,
    seed: int = 0,
    frame_size: tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT),
) -> Frame:
    """构造合成帧：小地图 = 4px 纯色边框 + 内部底色（含噪点）+ 可选黄点。

    marker 是**小地图内相对坐标**，marker_abs 是**整帧绝对坐标**（用来画小地图外的黄点）。
    brown 是 (相对 x, 相对 y, 宽, 高)，用 A 逆向得到的棕黄 (50,105,175) 填充。
    frame_size 用来构造非 640x480 的帧（分辨率鲁棒性回归测试）。
    """
    frame_width, frame_height = frame_size
    rng = np.random.default_rng(seed)
    image = np.full((frame_height, frame_width, 3), OUTER_BGR, dtype=np.uint8)
    width, height = size
    image[top : top + height, left : left + width] = INNER_BGR
    region = image[top : top + height, left : left + width]
    noise = rng.integers(-noise_amp, noise_amp + 1, size=region.shape, dtype=np.int16)
    region[:] = np.clip(region.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if brown is not None:
        brown_x, brown_y, brown_w, brown_h = brown
        region[brown_y : brown_y + brown_h, brown_x : brown_x + brown_w] = BROWN_BGR

    if texture:
        for index, (block_x, block_y) in enumerate(TEXTURE_BLOCKS):
            shade = 90 if index % 2 else 210
            region[block_y : block_y + 14, block_x : block_x + 14] = (shade, shade, shade)
        for disk_x, disk_y in TEXTURE_DISKS:
            _fill_disk(region, disk_x, disk_y, 6, (200, 200, 200))

    if marker is not None:
        _fill_disk(region, marker[0], marker[1], MARKER_RADIUS, MARKER_RGB)
    if marker_abs is not None:
        _fill_disk(image, marker_abs[0], marker_abs[1], MARKER_RADIUS, MARKER_RGB)

    image[top : top + height, left : left + BORDER_PX] = border_gray
    image[top : top + height, left + width - BORDER_PX : left + width] = border_gray
    image[top : top + BORDER_PX, left : left + width] = border_gray
    image[top + height - BORDER_PX : top + height, left : left + width] = border_gray
    return Frame(data=image, source="mock", captured_at=0.0)


def _noise_only_frame(seed: int = 5) -> Frame:
    """整帧随机噪点：没有任何矩形结构，必须定位失败。"""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=(FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    return Frame(data=data, source="mock", captured_at=0.0)


def _uniform_frame(value: int = 20) -> Frame:
    """纯色帧：没有任何梯度，必须定位失败。"""
    data = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), value, dtype=np.uint8)
    return Frame(data=data, source="mock", captured_at=0.0)


def _assert_roi_matches(
    roi: MinimapRoi,
    left: int,
    top: int,
    width: int,
    height: int,
    tolerance: int = ROI_TOL,
) -> None:
    """断言 ROI 与真值在容差内一致。"""
    assert abs(roi.left - left) <= tolerance, f"left 偏差过大：{roi.left} vs {left}"
    assert abs(roi.top - top) <= tolerance, f"top 偏差过大：{roi.top} vs {top}"
    assert abs(roi.width - width) <= tolerance, f"width 偏差过大：{roi.width} vs {width}"
    assert abs(roi.height - height) <= tolerance, f"height 偏差过大：{roi.height} vs {height}"


# ----------------------------------------------------------------- 合成帧 helper


def test_synthetic_frame_is_valid_capture_frame() -> None:
    """合成帧必须满足 capture.Frame 的契约（HxWx3、uint8、source 非空）。"""
    frame = _make_frame()
    assert isinstance(frame, Frame)
    assert frame.data.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert frame.data.dtype == np.uint8
    assert frame.source == "mock"
    assert frame.width == FRAME_WIDTH
    assert frame.height == FRAME_HEIGHT


def test_synthetic_frame_border_uses_injected_gray() -> None:
    """边框必须是注入的纯色（4px），这样换灰度就能验证「无硬编码 BGR 常量」。"""
    frame = _make_frame(border_gray=150)
    assert np.all(frame.data[MINIMAP_TOP + 1, MINIMAP_LEFT : MINIMAP_LEFT + 4] == 150)
    assert np.all(frame.data[MINIMAP_TOP : MINIMAP_TOP + 4, MINIMAP_LEFT + 1] == 150)


def test_synthetic_frame_marker_is_radius_five_disk() -> None:
    """黄点必须是半径 5 的圆盘：面积 81 像素、包围盒 11x11。"""
    frame = _make_frame(marker=(60, 120))
    patch = frame.data[
        MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE,
        MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE,
    ]
    mask = np.all(patch == MARKER_RGB, axis=2)
    assert int(mask.sum()) == 81
    ys, xs = np.nonzero(mask)
    assert int(xs.min()) == 55 and int(xs.max()) == 65
    assert int(ys.min()) == 115 and int(ys.max()) == 125


# ----------------------------------------------------------------- MinimapFrameLocator


def test_locate_default_frame_returns_expected_roi() -> None:
    """默认合成帧上必须定位到 (400,20,200x200) ±3px，并带 confidence 与 source。"""
    roi = MinimapFrameLocator().locate(_make_frame())
    assert isinstance(roi, MinimapRoi)
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)
    assert roi.source in {SOURCE_MINIMAP_FRAME, SOURCE_MINIMAP_LINES}
    assert 0.0 < roi.confidence <= 1.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_locate_is_stable_across_noise_seeds(seed: int) -> None:
    """内部噪点换随机种子仍必须稳定命中同一个外框（不是靠运气）。"""
    roi = MinimapFrameLocator().locate(_make_frame(seed=seed))
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)


@pytest.mark.parametrize("border_gray", [150, 238, 120])
def test_locate_ignores_border_gray(border_gray: int) -> None:
    """边框灰度换 150/238/120 都成功：证明判定不依赖绝对 BGR 常量。"""
    roi = MinimapFrameLocator().locate(_make_frame(border_gray=border_gray))
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)


@pytest.mark.parametrize(
    ("side", "left", "marker"),
    [(140, 430, (40, 70)), (260, 360, (80, 150))],
    ids=["140px", "260px"],
)
def test_locate_handles_minimap_scales(side: int, left: int, marker: tuple[int, int]) -> None:
    """小地图 140px / 260px 两种尺度都必须定位成功（多尺度搜索生效）。"""
    frame = _make_frame(size=(side, side), left=left, marker=marker)
    roi = MinimapFrameLocator().locate(frame)
    _assert_roi_matches(roi, left, MINIMAP_TOP, side, side)


def test_locate_handles_non_square_minimap() -> None:
    """非正方形 220x180 也必须定位成功（长宽比判据不能误杀）。"""
    frame = _make_frame(size=(220, 180), left=380, top=60, marker=(100, 90))
    roi = MinimapFrameLocator().locate(frame)
    _assert_roi_matches(roi, 380, 60, 220, 180)


@pytest.mark.parametrize("seed", [0, 1])
def test_locate_handles_textured_interior(seed: int) -> None:
    """小地图内部有大量纹理时仍必须定位成功（环模板只覆盖边框，不看内部）。"""
    frame = _make_frame(texture=True, seed=seed)
    roi = MinimapFrameLocator().locate(frame)
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)


#: 分辨率鲁棒性用例：(帧宽, 帧高, 小地图边长, 小地图左上角)。
#: 覆盖 16:9 高清屏与 4:3 老屏，且小地图占帧短边 20%~42%。
RESOLUTION_CASES = (
    (1280, 720, 150, (1100, 30)),
    (1280, 720, 200, (1000, 40)),
    (1280, 720, 300, (950, 40)),
    (1920, 1080, 250, (1600, 40)),
    (854, 480, 140, (700, 20)),
)


@pytest.mark.parametrize(("frame_w", "frame_h", "side", "origin"), RESOLUTION_CASES)
def test_locate_is_resolution_independent(
    frame_w: int, frame_h: int, side: int, origin: tuple[int, int]
) -> None:
    """换分辨率仍必须定位成功（回归：判据曾被整帧分位归一化污染，720p 下必挂）。

    曾经的 bug：边框能量比用「整帧 99.5 分位」归一化后的梯度来算，归一化系数
    随帧内容变化（同一张小地图在 640x480 帧里峰值 481、在 1280x720 帧里峰值 41），
    于是 720p 下背景噪声被放大到与真边框同量级，所有候选都被判据拒绝。
    现在改用原始 Sobel 梯度 + 绝对能量下限，同一张图在任何分辨率下都测得同一个数。
    """
    left, top = origin
    frame = _make_frame(
        size=(side, side),
        left=left,
        top=top,
        marker=(side // 3, side // 2),
        frame_size=(frame_w, frame_h),
    )
    roi = MinimapFrameLocator().locate(frame)
    _assert_roi_matches(roi, left, top, side, side)


@pytest.mark.parametrize(("frame_w", "frame_h", "side", "origin"), RESOLUTION_CASES)
def test_marker_detection_is_resolution_independent(
    frame_w: int, frame_h: int, side: int, origin: tuple[int, int]
) -> None:
    """换分辨率后黄点相对坐标仍必须准确（定位→检测整条链路都不依赖帧尺寸）。"""
    left, top = origin
    marker = (side // 3, side // 2)
    frame = _make_frame(
        size=(side, side),
        left=left,
        top=top,
        marker=marker,
        frame_size=(frame_w, frame_h),
    )
    position = SelfLocator().locate(frame)
    assert abs(position.minimap_x - marker[0]) <= MARKER_TOL
    assert abs(position.minimap_y - marker[1]) <= MARKER_TOL


def test_ring_energy_is_scale_invariant() -> None:
    """同一张小地图放进不同分辨率的帧里，ring_energy 必须基本不变。

    这是上面两个回归测试的根因断言：ring_energy 是原始 Sobel 强度，与帧尺寸无关；
    而 side_energy_ratio 是比值，也不该随分辨率漂移。
    """
    energies: list[float] = []
    ratios: list[float] = []
    for frame_w, frame_h in ((640, 480), (1280, 720), (1920, 1080)):
        side = 200
        left, top = frame_w - side - 40, 20
        frame = _make_frame(
            size=(side, side), left=left, top=top, frame_size=(frame_w, frame_h)
        )
        gray, grad = _gray_and_gradient(frame.data)
        metrics = _rect_metrics(
            gray, grad, left, top, side, side, frame_short=min(frame_w, frame_h)
        )
        assert metrics is not None
        energies.append(metrics.ring_energy)
        ratios.append(metrics.side_energy_ratio)
    spread = max(energies) - min(energies)
    assert spread <= 0.1 * max(energies), f"ring_energy 随分辨率漂移：{energies}"
    assert min(ratios) > 5.0, f"边框能量比过低：{ratios}"


def test_rect_metrics_has_absolute_energy_floor() -> None:
    """ring_energy 是绝对判据：内部纹理再密、边上没有线也必须被挡掉。

    相对判据在「内部纹理比边框还强」时会失效（分母被抬高），绝对下限负责兜底。
    """
    frame = _make_frame(texture=True)
    gray, grad = _gray_and_gradient(frame.data)
    # 取一块纯内部区域（避开四条边）当假矩形：ring_energy 应该远低于下限。
    metrics = _rect_metrics(
        gray,
        grad,
        MINIMAP_LEFT + 20,
        MINIMAP_TOP + 20,
        MINIMAP_SIDE - 40,
        MINIMAP_SIDE - 40,
        frame_short=FRAME_HEIGHT,
    )
    assert metrics is not None
    assert metrics.ring_energy < MIN_RING_ENERGY, f"内部假矩形能量过高：{metrics.ring_energy}"
    assert _metrics_pass(metrics) is False


def test_locate_raises_when_frame_has_no_minimap() -> None:
    """整帧噪点没有任何矩形结构：必须抛 MinimapFrameNotFound，绝不猜坐标。"""
    with pytest.raises(MinimapFrameNotFound):
        MinimapFrameLocator().locate(_noise_only_frame())


def test_locate_raises_on_uniform_frame() -> None:
    """纯色帧没有任何梯度：必须抛 MinimapFrameNotFound。"""
    with pytest.raises(MinimapFrameNotFound):
        MinimapFrameLocator().locate(_uniform_frame())


def test_locate_raises_on_tiny_frame() -> None:
    """5x5 帧尺寸过小：必须显式抛错（不是返回一个瞎猜的 ROI）。"""
    tiny = Frame(data=np.full((5, 5, 3), 20, dtype=np.uint8), source="mock", captured_at=0.0)
    with pytest.raises(SelfLocatorError):
        MinimapFrameLocator().locate(tiny)


def test_as_bgr_array_rejects_non_three_channel() -> None:
    """灰度图 / 四通道图必须被显式拒绝，不能当 BGR 硬解。"""
    with pytest.raises(SelfLocatorError):
        _as_bgr_array(SimpleNamespace(data=np.zeros((10, 10), dtype=np.uint8)))
    with pytest.raises(SelfLocatorError):
        _as_bgr_array(SimpleNamespace(data=np.zeros((10, 10, 4), dtype=np.uint8)))


def test_as_bgr_array_returns_contiguous_uint8() -> None:
    """合法 BGR 帧必须被规整成连续 uint8 数组（后续 OpenCV 调用依赖这一点）。"""
    frame = _make_frame()
    array = _as_bgr_array(frame)
    assert array.dtype == np.uint8
    assert array.flags["C_CONTIGUOUS"]
    assert array.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)


# ----------------------------------------------------------------- 注入 Template 分支


def _minimap_crop(frame: Frame) -> np.ndarray:
    """从合成帧里抠出小地图区域（作为外框模板的原料）。"""
    return frame.data[
        MINIMAP_TOP : MINIMAP_TOP + MINIMAP_SIDE, MINIMAP_LEFT : MINIMAP_LEFT + MINIMAP_SIDE
    ].copy()


def test_template_branch_returns_template_source() -> None:
    """注入外框模板后必须走模板匹配分支，source = minimap_frame_template。"""
    frame = _make_frame()
    template = Template.from_image("minimap_frame", _minimap_crop(frame))
    roi = MinimapFrameLocator(template=template).locate(frame)
    assert roi.source == SOURCE_MINIMAP_TEMPLATE
    assert roi.confidence == pytest.approx(1.0, abs=0.01)
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)


def test_has_template_reports_injected_template() -> None:
    """has_template 必须如实反映是否注入了外框模板（便于日志审计）。"""
    assert MinimapFrameLocator().has_template is False
    template = Template.from_image("minimap_frame", _minimap_crop(_make_frame()))
    assert MinimapFrameLocator(template=template).has_template is True


def test_template_branch_raises_when_template_absent() -> None:
    """帧内没有外框模板时抛 MinimapFrameNotFound（模板分支同样不猜）。"""
    template = Template.from_image("minimap_frame", _minimap_crop(_make_frame()))
    with pytest.raises(MinimapFrameNotFound):
        MinimapFrameLocator(template=template).locate(_uniform_frame())


def test_template_branch_rejects_low_confidence_match() -> None:
    """模板最高分低于 min_confidence 时必须拒绝（低置信绝不返回位置）。"""
    frame = _make_frame()
    weak = _minimap_crop(frame)
    weak[:, :] = (255, 255, 255)
    weak[10:190, 10:190] = _minimap_crop(frame)[10:190, 10:190]
    template = Template.from_image("weak_frame", weak)
    locator = MinimapFrameLocator(
        template=template,
        matcher=TemplateMatcher(min_confidence=0.5),
        min_confidence=0.9,
    )
    with pytest.raises(MinimapFrameNotFound):
        locator.locate(frame)


def test_frame_locator_rejects_non_template_argument() -> None:
    """template 参数必须是 Template，传字符串必须显式抛错。"""
    with pytest.raises(SelfLocatorError):
        MinimapFrameLocator(template="not-a-template")  # type: ignore[arg-type]


# ----------------------------------------------------------------- MinimapRoi


def test_minimap_roi_geometry_properties() -> None:
    """ROI 的 right / bottom / area / short_side 必须与几何定义一致。"""
    roi = MinimapFrameLocator().locate(_make_frame())
    assert roi.right == roi.left + roi.width
    assert roi.bottom == roi.top + roi.height
    assert roi.area == roi.width * roi.height
    assert roi.short_side == min(roi.width, roi.height)


def test_minimap_roi_contains_relative_point() -> None:
    """contains 只认小地图内相对坐标（左闭右开）。"""
    roi = MinimapFrameLocator().locate(_make_frame())
    assert roi.contains(60, 120) is True
    assert roi.contains(-1, 5) is False
    assert roi.contains(float(roi.width), 0) is False


def test_minimap_roi_as_roi_and_crop() -> None:
    """as_roi / crop 必须裁出与 ROI 等尺寸的小地图子帧，并保留 source。"""
    frame = _make_frame()
    roi = MinimapFrameLocator().locate(frame)
    capture_roi = roi.as_roi()
    assert (capture_roi.left, capture_roi.top) == (roi.left, roi.top)
    cropped = roi.crop(frame)
    assert cropped.data.shape == (roi.height, roi.width, 3)
    assert cropped.source == frame.source


@pytest.mark.parametrize(
    "kwargs",
    [
        {"left": -1},
        {"top": -2},
        {"width": 0},
        {"height": -5},
        {"left": True},
        {"width": 10.0},
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": True},
        {"source": ""},
    ],
)
def test_minimap_roi_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    """ROI 的坐标 / 置信度 / 来源都必须显式校验（bool 不算整数、source 不得为空）。"""
    base: dict[str, object] = {
        "left": 10,
        "top": 20,
        "width": 30,
        "height": 40,
        "confidence": 0.9,
        "source": "minimap",
    }
    base.update(kwargs)
    with pytest.raises(SelfLocatorError):
        MinimapRoi(**base)  # type: ignore[arg-type]


def test_minimap_roi_str_carries_source_and_confidence() -> None:
    """日志可读性：__str__ 必须带 source 与 confidence（验收门要求日志含来源）。"""
    roi = MinimapRoi(left=1, top=2, width=3, height=4, confidence=0.75, source=SOURCE_MINIMAP_FRAME)
    text = str(roi)
    assert SOURCE_MINIMAP_FRAME in text
    assert "0.750" in text


# ----------------------------------------------------------------- SelfMarkerDetector


def test_detect_finds_marker_at_expected_relative_position() -> None:
    """黄点画在小地图相对 (60,120) 时，检测结果误差必须 ≤2px。"""
    frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(frame)
    position = SelfMarkerDetector().detect(frame, roi)
    assert abs(position.minimap_x - 60) <= MARKER_TOL
    assert abs(position.minimap_y - 120) <= MARKER_TOL


@pytest.mark.parametrize(
    ("marker", "frame_left", "frame_top"),
    [
        ((100, 100), 400, 20),
        ((10, 10), 400, 20),
        ((190, 190), 400, 20),
        ((10, 100), 400, 20),
    ],
    ids=["center", "top-left", "bottom-right", "left-edge"],
)
def test_detect_handles_marker_positions(
    marker: tuple[int, int], frame_left: int, frame_top: int
) -> None:
    """黄点换位置（中心 / 角落 / 边缘）仍必须准确，误差 ≤2px。"""
    frame = _make_frame(marker=marker, left=frame_left, top=frame_top)
    roi = MinimapFrameLocator().locate(frame)
    position = SelfMarkerDetector().detect(frame, roi)
    assert abs(position.minimap_x - marker[0]) <= MARKER_TOL
    assert abs(position.minimap_y - marker[1]) <= MARKER_TOL


@pytest.mark.parametrize(
    ("side", "left", "marker"),
    [(140, 430, (40, 70)), (260, 360, (80, 150))],
    ids=["140px", "260px"],
)
def test_detect_handles_minimap_scales(side: int, left: int, marker: tuple[int, int]) -> None:
    """小地图换尺度后黄点相对坐标仍然准确（相对量不随尺度漂移）。"""
    frame = _make_frame(size=(side, side), left=left, marker=marker)
    roi = MinimapFrameLocator().locate(frame)
    position = SelfMarkerDetector().detect(frame, roi)
    assert abs(position.minimap_x - marker[0]) <= MARKER_TOL
    assert abs(position.minimap_y - marker[1]) <= MARKER_TOL


def test_detect_reports_confidence_source_area_and_bbox() -> None:
    """检测结果必须带 confidence / source / dot_area / dot_bbox（硬约束 5）。"""
    frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(frame)
    position = SelfMarkerDetector().detect(frame, roi)
    assert position.source == SOURCE_SELF_MARKER
    assert 0.0 < position.confidence <= 1.0
    assert position.dot_area == 81
    box_left, box_top, box_w, box_h = position.dot_bbox
    assert (box_w, box_h) == (11, 11)
    assert abs(box_left + box_w / 2 - position.minimap_x) <= 1.0
    assert abs(box_top + box_h / 2 - position.minimap_y) <= 1.0


def test_detect_raises_when_minimap_has_no_marker() -> None:
    """小地图内没有黄点时必须抛 SelfMarkerNotFound。"""
    frame = _make_frame(marker=None)
    roi = MinimapFrameLocator().locate(frame)
    with pytest.raises(SelfMarkerNotFound):
        SelfMarkerDetector().detect(frame, roi)


def test_detect_does_not_mistake_brown_region_for_marker() -> None:
    """A 的棕黄底色 (50,105,175) 不得被误判成黄点。"""
    frame = _make_frame(marker=None, brown=(20, 20, 60, 60))
    roi = MinimapFrameLocator().locate(frame)
    with pytest.raises(SelfMarkerNotFound):
        SelfMarkerDetector().detect(frame, roi)


def test_detect_finds_marker_next_to_brown_region() -> None:
    """棕黄区域存在时，真实黄点仍必须被找到（掩码只排除底色，不吞掉黄点）。"""
    frame = _make_frame(marker=(120, 120), brown=(20, 20, 60, 60))
    roi = MinimapFrameLocator().locate(frame)
    position = SelfMarkerDetector().detect(frame, roi)
    assert abs(position.minimap_x - 120) <= MARKER_TOL
    assert abs(position.minimap_y - 120) <= MARKER_TOL


def test_detect_ignores_yellow_outside_minimap() -> None:
    """黄点画在小地图外（整帧 (100,300)）时不得被检出：只看 ROI 内。"""
    frame = _make_frame(marker=None, marker_abs=(100, 300))
    roi = MinimapFrameLocator().locate(frame)
    with pytest.raises(SelfMarkerNotFound):
        SelfMarkerDetector().detect(frame, roi)


def test_detect_rejects_minimap_roi_outside_frame() -> None:
    """ROI 越出帧范围时必须抛错，而不是静默裁出错误区域。"""
    frame = _make_frame(marker=(60, 120))
    bad_roi = MinimapRoi(left=400, top=20, width=400, height=400, confidence=0.9, source="bad")
    with pytest.raises(CaptureRoiError):
        SelfMarkerDetector().detect(frame, bad_roi)


def test_detect_raises_when_confidence_below_threshold() -> None:
    """黄点置信度低于阈值时必须抛 SelfMarkerNotFound（低置信绝不返回位置）。"""
    frame = _make_frame(marker=(60, 120))
    roi = MinimapFrameLocator().locate(frame)
    with pytest.raises(SelfMarkerNotFound):
        SelfMarkerDetector(min_confidence=0.99).detect(frame, roi)


def test_brown_mask_only_selects_brown() -> None:
    """棕黄掩码只命中棕黄底色，不命中内部底色 / 黄点 / 帧底色。"""
    patch = np.full((10, 10, 3), BROWN_BGR, dtype=np.uint8)
    assert int(_brown_mask(patch).sum()) == 100
    for color in (INNER_BGR, MARKER_RGB, OUTER_BGR):
        solid = np.full((10, 10, 3), color, dtype=np.uint8)
        assert int(_brown_mask(solid).sum()) == 0


# ----------------------------------------------------------------- SelfLocator


def test_self_locator_returns_self_position() -> None:
    """组合入口必须返回 SelfPosition（小地图相对像素 + 定位信息）。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    assert isinstance(position, SelfPosition)
    assert abs(position.minimap_x - 60) <= MARKER_TOL
    assert abs(position.minimap_y - 120) <= MARKER_TOL


def test_self_locator_position_confidence_and_source() -> None:
    """硬约束 5：输出必须带 confidence ∈ (0,1] 与非空 source。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    assert 0.0 < position.confidence <= 1.0
    assert position.source
    assert position.source == SOURCE_SELF_MARKER


def test_self_locator_coordinates_stay_inside_minimap() -> None:
    """相对坐标必须落在 [0,width) / [0,height) 内（越界会被 SelfPosition 拒绝）。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    assert 0 <= position.minimap_x < position.minimap.width
    assert 0 <= position.minimap_y < position.minimap.height


def test_self_locator_rejects_low_confidence() -> None:
    """min_confidence=0.99 时必须抛 SelfLocatorError 子类：低置信绝不返回位置。"""
    with pytest.raises(SelfLocatorError):
        SelfLocator(min_confidence=0.99).locate(_make_frame(marker=(60, 120)))


def test_self_locator_raises_when_minimap_missing() -> None:
    """帧内没有小地图时必须抛 SelfLocatorError（组合入口不降级、不猜）。"""
    with pytest.raises(SelfLocatorError):
        SelfLocator().locate(_uniform_frame())


def test_self_locator_raises_when_marker_missing() -> None:
    """有小地图但没有黄点时必须抛 SelfLocatorError 子类。"""
    with pytest.raises(SelfLocatorError):
        SelfLocator().locate(_make_frame(marker=None))


def test_self_locator_accepts_injected_components() -> None:
    """允许注入 frame_locator / marker_detector（便于替换与 A/B 实测）。"""
    frame_locator = MinimapFrameLocator(min_confidence=0.3)
    marker_detector = SelfMarkerDetector(min_confidence=0.3)
    locator = SelfLocator(
        frame_locator=frame_locator, marker_detector=marker_detector, min_confidence=0.3
    )
    assert locator.frame_locator is frame_locator
    assert locator.marker_detector is marker_detector
    assert locator.min_confidence == 0.3
    assert isinstance(locator.locate(_make_frame(marker=(60, 120))), SelfPosition)


def test_self_locator_locate_minimap_returns_roi() -> None:
    """locate_minimap 只定位外框，不检测黄点（两步可分别单独用）。"""
    roi = SelfLocator().locate_minimap(_make_frame(marker=None))
    assert isinstance(roi, MinimapRoi)
    _assert_roi_matches(roi, MINIMAP_LEFT, MINIMAP_TOP, MINIMAP_SIDE, MINIMAP_SIDE)


def test_self_locator_str_describes_components() -> None:
    """__str__ 必须能用于日志审计（含阈值与两个子组件）。"""
    text = str(SelfLocator())
    assert "SelfLocator" in text
    assert "MinimapFrameLocator" in text
    assert "SelfMarkerDetector" in text


# ----------------------------------------------------------------- 硬约束 3：坐标系


def test_frame_point_adds_minimap_offset() -> None:
    """硬约束 3：frame_point() 必须 = (minimap.left + x, minimap.top + y)。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    expected = (
        position.minimap.left + position.minimap_x,
        position.minimap.top + position.minimap_y,
    )
    assert position.frame_point() == expected


def test_as_map_input_returns_minimap_relative_pixels() -> None:
    """交给 spatial 换算层的只能是**小地图内相对像素**，不是整帧坐标。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    assert position.as_map_input() == (position.minimap_x, position.minimap_y)
    frame_x, frame_y = position.frame_point()
    assert position.as_map_input()[0] == frame_x - position.minimap.left
    assert position.as_map_input()[1] == frame_y - position.minimap.top


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": True},
        {"source": ""},
        {"dot_area": 0},
        {"minimap_x": -1},
        {"minimap_x": 250},
        {"minimap_y": 250},
    ],
)
def test_self_position_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    """SelfPosition 必须拒绝越界坐标 / 非法置信度 / 空 source（绝不自造坐标）。"""
    base: dict[str, object] = {
        "minimap_x": 60,
        "minimap_y": 120,
        "minimap": MinimapRoi(
            left=MINIMAP_LEFT,
            top=MINIMAP_TOP,
            width=MINIMAP_SIDE,
            height=MINIMAP_SIDE,
            confidence=0.9,
            source=SOURCE_MINIMAP_FRAME,
        ),
        "confidence": 0.7,
        "source": SOURCE_SELF_MARKER,
        "dot_area": 81,
        "dot_bbox": (55, 115, 11, 11),
    }
    base.update(kwargs)
    with pytest.raises(SelfLocatorError):
        SelfPosition(**base)  # type: ignore[arg-type]


def test_self_position_is_confident_uses_threshold() -> None:
    """is_confident 必须按阈值判定：低于阈值即不置信（供上层拒绝输入）。"""
    position = SelfLocator().locate(_make_frame(marker=(60, 120)))
    assert position.is_confident(0.5) is True
    assert position.is_confident(0.9) is False


# ----------------------------------------------------------------- 模块边界（硬约束）


def _module_imports() -> set[str]:
    """解析 self_locator.py 的顶层 import 模块名。"""
    tree = ast.parse(SELF_LOCATOR_PATH.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def test_self_locator_imports_no_decision_layers() -> None:
    """禁止 3：perception 内不得 import spatial / decision / loop / input / safety。"""
    banned = {"spatial", "decision", "loop", "input", "safety"}
    assert _module_imports() & banned == set()


def test_self_locator_does_not_convert_to_world() -> None:
    """边界：本模块只输出小地图相对像素，不做 world 换算（换算归 spatial）。"""
    source = SELF_LOCATOR_PATH.read_text(encoding="utf-8")
    assert "to_world" not in source


def test_self_locator_only_imports_capture_and_perception() -> None:
    """允许的跨包依赖只有 capture（取帧）与 perception（模板）；其余一律不允许。"""
    allowed = {"capture", "perception"}
    internal = {
        "core",
        "input",
        "spatial",
        "decision",
        "behavior",
        "loop",
        "safety",
        "knowledge",
        "quality",
        "webui",
        "cli",
        "tests",
    }
    assert _module_imports() & internal == set()
    assert _module_imports() & {"capture", "perception"} == allowed


# ----------------------------------------------------------------- 构造参数校验


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_confidence": 1.5},
        {"min_confidence": -0.1},
        {"min_side": 4},
        {"min_ratio": 0.0},
        {"max_ratio": 0.0},
        {"min_ratio": 0.8, "max_ratio": 0.5},
        {"ring_thickness_ratio": 0.5},
        {"ring_thickness_ratio": 0.0},
        {"scale_steps": 0},
    ],
)
def test_frame_locator_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    """外框定位器的阈值 / 比例 / 步数都必须显式校验，避免静默退化。"""
    with pytest.raises(SelfLocatorError):
        MinimapFrameLocator(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_confidence": 2.0},
        {"hue_lo": 50, "hue_hi": 10},
        {"hue_lo": -1},
        {"hue_hi": 200},
        {"sat_lo": 300},
        {"value_lo": 300},
        {"value_lo": 100, "value_cap": 50},
        {"max_area_ratio": 0.0},
        {"min_area": 0},
    ],
)
def test_marker_detector_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    """黄点检测器的 HSV 区间 / 面积约束都必须显式校验。"""
    with pytest.raises(SelfLocatorError):
        SelfMarkerDetector(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("min_confidence", [1.5, -0.5])
def test_self_locator_rejects_invalid_min_confidence(min_confidence: float) -> None:
    """组合入口的 min_confidence 必须落在 [0,1]，越界必须显式抛错。"""
    with pytest.raises(SelfLocatorError):
        SelfLocator(min_confidence=min_confidence)


# ----------------------------------------------------------------- 相对量判据（内部实现）


@pytest.mark.parametrize(("side", "thickness"), [(20, 2), (40, 1)], ids=["20/2", "40/1"])
def test_ring_template_is_hollow_square(side: int, thickness: int) -> None:
    """环模板必须只有边框是 1、内部全 0（内部内容不参与匹配）。"""
    ring = _ring_template(side, thickness)
    assert ring.shape == (side, side)
    assert ring.dtype == np.float32
    assert set(np.unique(ring)) == {0.0, 1.0}
    assert ring[:thickness].all() and ring[-thickness:].all()
    assert ring[:, :thickness].all() and ring[:, -thickness:].all()
    assert ring[side // 2, side // 2] == 0.0


def test_rect_metrics_pass_on_synthetic_minimap() -> None:
    """真值矩形必须通过三条无量纲判据（梯度能量比 / 均匀度 / 灰度差 / 长宽比）。"""
    frame = _make_frame()
    gray, grad = _gray_and_gradient(frame.data)
    metrics = _rect_metrics(
        gray,
        grad,
        MINIMAP_LEFT,
        MINIMAP_TOP,
        MINIMAP_SIDE,
        MINIMAP_SIDE,
        frame_short=FRAME_HEIGHT,
    )
    assert metrics is not None
    assert metrics.side_energy_ratio >= MIN_RING_ENERGY_RATIO
    assert metrics.border_uniformity >= MIN_BORDER_UNIFORMITY
    assert metrics.border_contrast >= MIN_BORDER_CONTRAST
    assert metrics.aspect_ratio <= MAX_ASPECT_RATIO
    assert _metrics_pass(metrics) is True


def test_rect_metrics_returns_none_for_degenerate_rect() -> None:
    """退化矩形（过小 / 越界）必须返回 None，而不是算出一堆无意义指标。"""
    gray, grad = _gray_and_gradient(_make_frame().data)
    assert _rect_metrics(gray, grad, 0, 0, 3, 3, frame_short=FRAME_HEIGHT) is None
    assert _rect_metrics(gray, grad, 100, 100, 700, 700, frame_short=FRAME_HEIGHT) is None


# ----------------------------------------------------------------- 包导出（perception/__init__.py）


#: 本模块新增的常量导出（追加进既有常量段，按字母序）。
NEW_CONSTANT_EXPORTS = (
    "SOURCE_MINIMAP_FRAME",
    "SOURCE_MINIMAP_LINES",
    "SOURCE_MINIMAP_TEMPLATE",
    "SOURCE_SELF_MARKER",
)
#: 本模块新增的类导出（追加进既有类段，按字母序）。
NEW_CLASS_EXPORTS = (
    "MinimapFrameLocator",
    "MinimapFrameNotFound",
    "MinimapRoi",
    "SelfLocator",
    "SelfLocatorError",
    "SelfMarkerDetector",
    "SelfMarkerNotFound",
    "SelfPosition",
)
NEW_EXPORTS = NEW_CONSTANT_EXPORTS + NEW_CLASS_EXPORTS

#: 阶段 3 已有的导出（本模块只做追加，不得重排或删除）。
EXISTING_EXPORTS = (
    "BMP_MAGIC",
    "CTC_BLANK_INDEX",
    "DEFAULT_CLASS_LABELS",
    "DEFAULT_IOU_THRESHOLD",
    "DEFAULT_MIN_CONFIDENCE",
    "DEPRECATED_BBOX_MAPPING",
    "DETECTION_SOURCE_FUSION",
    "DETECTION_SOURCE_ONNX",
    "DETECTION_SOURCE_TEMPLATE",
    "MODEL_INPUT_HEIGHT",
    "MODEL_WIDTH_STRIDE",
    "PNG_MAGIC",
    "TEMPLATE_SUFFIXES",
    "BoundingBox",
    "Detection",
    "Fusion",
    "FusionConfig",
    "FusionError",
    "FusionStats",
    "ImageIoError",
    "ModelInfo",
    "OnnxDetector",
    "OnnxModelError",
    "Template",
    "TemplateMatcher",
    "TemplateMatchError",
    "decode_bmp",
    "decode_png",
    "iou",
    "load_image",
    "load_templates",
    "resize_nearest",
    "to_gray",
)


def test_self_locator_names_are_exported_from_package() -> None:
    """新增名字必须可从包根访问，且导出对象与模块内定义一致。"""
    for name in NEW_EXPORTS:
        assert name in perception.__all__, f"perception.__all__ 缺少 {name}"
        assert hasattr(perception, name), f"perception 缺少属性 {name}"
    assert perception.SOURCE_MINIMAP_FRAME == SOURCE_MINIMAP_FRAME
    assert perception.SOURCE_MINIMAP_LINES == SOURCE_MINIMAP_LINES
    assert perception.SOURCE_MINIMAP_TEMPLATE == SOURCE_MINIMAP_TEMPLATE
    assert perception.SOURCE_SELF_MARKER == SOURCE_SELF_MARKER
    assert perception.SelfLocator is SelfLocator
    assert perception.MinimapRoi is MinimapRoi
    assert perception.SelfPosition is SelfPosition
    assert perception.DEFAULT_MIN_CONFIDENCE == DEFAULT_MIN_CONFIDENCE


def test_export_grouping_keeps_alphabetical_order() -> None:
    """既有约定：常量 / 类 / 函数三段连续，且每段内部严格字母序，不得重复。"""
    names = list(perception.__all__)
    constants = [name for name in names if name.isupper()]
    classes = [name for name in names if not name.isupper() and name[0].isupper()]
    functions = [name for name in names if not name.isupper() and name[0].islower()]
    assert names[: len(constants)] == constants, "常量段必须排在最前且连续"
    assert names[len(constants) : len(constants) + len(classes)] == classes, "类段必须紧随常量段"
    assert names[len(constants) + len(classes) :] == functions, "函数段必须排在最后"
    # 仓库既有约定是**忽略大小写**的字母序（见 TemplateMatcher / TemplateMatchError）。
    assert constants == sorted(constants, key=str.lower), "常量导出必须保持字母序"
    assert classes == sorted(classes, key=str.lower), "类导出必须保持字母序"
    assert functions == sorted(functions, key=str.lower), "函数导出必须保持字母序"
    assert len(names) == len(set(names)), "__all__ 不得出现重复名字"


def test_existing_exports_are_preserved() -> None:
    """阶段 3 已有导出必须原样保留（本模块只允许追加）。"""
    for name in EXISTING_EXPORTS:
        assert name in perception.__all__, f"已有导出被误删：{name}"
        assert hasattr(perception, name), f"已有导出无法访问：{name}"


# ----------------------------------------------------------------- README 文档一致性


def test_readme_documents_self_locator_section() -> None:
    """README 必须新增「小地图与角色定位（self_locator.py）」一节，并保留四章节标题。"""
    text = README_PATH.read_text(encoding="utf-8")
    assert "小地图与角色定位" in text, "README 缺少「小地图与角色定位」一节"
    assert "self_locator.py" in text
    for heading in ("职责", "输入", "输出", "禁止事项"):
        assert heading in text, f"README 缺少「{heading}」章节"
    assert "SelfPosition" in text
    assert "MinimapRoi" in text


def test_readme_no_longer_claims_opencv_is_unused() -> None:
    """README 不得再声称 opencv 未引入（self_locator 已用 opencv-python-headless）。"""
    text = README_PATH.read_text(encoding="utf-8")
    assert "PIL / opencv **均未引入**" not in text
    assert "opencv-python-headless" in text


def test_readme_lists_self_locator_exports() -> None:
    """README「公开接口」必须列出 self_locator 的公开名字（包只暴露 README 声明的接口）。"""
    text = README_PATH.read_text(encoding="utf-8")
    for name in NEW_EXPORTS:
        assert name in text, f"README 公开接口未声明 {name}"
