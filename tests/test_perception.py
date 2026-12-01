"""perception 包单元测试：detector 结构、真实模型探针、fusion 低置信过滤、模板匹配。"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from capture.mock import MockCaptureProvider
from capture.provider import Frame
from perception.detector import (
    CTC_BLANK_INDEX,
    DEFAULT_CLASS_LABELS,
    DETECTION_SOURCE_ONNX,
    MODEL_INPUT_HEIGHT,
    BoundingBox,
    Detection,
    ModelInfo,
    OnnxDetector,
    OnnxModelError,
    resize_nearest,
)
from perception.fusion import (
    DETECTION_SOURCE_FUSION,
    Fusion,
    FusionConfig,
    FusionError,
    iou,
)
from perception.image_io import (
    PNG_MAGIC,
    ImageIoError,
    decode_bmp,
    decode_png,
    load_image,
    to_gray,
)
from perception.template import (
    DETECTION_SOURCE_TEMPLATE,
    Template,
    TemplateMatcher,
    TemplateMatchError,
    load_templates,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "data" / "legacy" / "model.onnx"
MODEL_AVAILABLE = MODEL_PATH.is_file()
needs_model = pytest.mark.skipif(
    not MODEL_AVAILABLE, reason="data/legacy/model.onnx 不在版本库（.gitignore 忽略）"
)

TEMPLATE_DIR = ROOT / "data" / "legacy" / "monster_templates"
TEMPLATES_AVAILABLE = TEMPLATE_DIR.is_dir() and any(TEMPLATE_DIR.iterdir())
needs_templates = pytest.mark.skipif(
    not TEMPLATES_AVAILABLE, reason="data/legacy/monster_templates/ 不在版本库（.gitignore 忽略）"
)


class _FakeSession:
    """模拟 onnxruntime InferenceSession，用于无模型文件的结构测试。"""

    class _Tensor:
        def __init__(self, name: str, shape: tuple[object, ...], type_: str) -> None:
            self.name = name
            self.shape = shape
            self.type = type_

    def __init__(self, indices: list[int], seq: int = 0) -> None:
        self._indices = np.asarray(indices, dtype=np.int64)
        self._seq = seq or len(indices)
        self.calls = 0

    def get_inputs(self) -> list[object]:
        return [self._Tensor("input1", (1, 3, 64, "image_wdith"), "tensor(float)")]

    def get_outputs(self) -> list[object]:
        return [self._Tensor("output", ("Transposeoutput_dim_0", "seq"), "tensor(int64)")]

    def run(self, _outputs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        assert feeds["input1"].ndim == 4, "喂入张量必须是 NCHW"
        return [self._indices.reshape(1, -1)]


def _frame(width: int = 320, height: int = 180) -> Frame:
    return MockCaptureProvider(width=width, height=height).grab()


def _detection(conf: float | None, label: str = "0", left: int = 0) -> Detection:
    return Detection(
        bbox=BoundingBox(left=left, top=0, width=40, height=40),
        label=label,
        confidence=conf,
        source="unit",
    )


def test_public_exports_match_readme() -> None:
    """README「公开接口」列出的名字必须都能从 perception 导入。"""
    import perception

    expected = {
        "OnnxDetector",
        "ModelInfo",
        "BoundingBox",
        "Detection",
        "Fusion",
        "FusionConfig",
        "FusionStats",
        "iou",
        "TemplateMatcher",
        "Template",
        "load_templates",
        "resize_nearest",
        "OnnxModelError",
        "FusionError",
        "TemplateMatchError",
        "ImageIoError",
        "load_image",
        "decode_bmp",
        "decode_png",
        "to_gray",
        "BMP_MAGIC",
        "PNG_MAGIC",
        "TEMPLATE_SUFFIXES",
        "DEPRECATED_BBOX_MAPPING",
        "DETECTION_SOURCE_ONNX",
        "DETECTION_SOURCE_TEMPLATE",
        "DETECTION_SOURCE_FUSION",
        "MODEL_INPUT_HEIGHT",
        "MODEL_WIDTH_STRIDE",
        "CTC_BLANK_INDEX",
    }
    missing = expected - set(perception.__all__)
    assert not missing, f"README 承诺但未导出：{missing}"
    missing_attr = {name for name in perception.__all__ if not hasattr(perception, name)}
    assert not missing_attr, f"__all__ 中的名字无法访问：{missing_attr}"


# ----------------------------------------------------------------- 基础结构


def test_resize_nearest_keeps_shape() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    out = resize_nearest(image, 6, 8)
    assert out.shape == (6, 8)
    out2 = resize_nearest(np.zeros((3, 4, 3), np.uint8), 6, 8)
    assert out2.shape == (6, 8, 3)


def test_resize_nearest_rejects_bad_sizes() -> None:
    with pytest.raises(OnnxModelError):
        resize_nearest(np.zeros((4, 4)), 0, 8)
    with pytest.raises(OnnxModelError):
        resize_nearest(np.zeros((4, 4, 3, 2)), 8, 8)


def test_bounding_box_validation() -> None:
    box = BoundingBox(left=10, top=20, width=30, height=40)
    assert box.right == 40
    assert box.bottom == 60
    assert box.area == 1200
    assert box.as_tuple() == (10, 20, 30, 40)
    with pytest.raises(OnnxModelError):
        BoundingBox(left=0, top=0, width=0, height=10)
    with pytest.raises(OnnxModelError):
        BoundingBox(left=-1, top=0, width=10, height=10)
    with pytest.raises(OnnxModelError):
        BoundingBox(left=0, top=0, width=True, height=10)


def test_detection_requires_confidence_and_source() -> None:
    """硬约束 5：Detection 必须带 confidence 与 source。"""
    good = _detection(0.9)
    assert good.confidence == 0.9
    assert good.source == "unit"
    assert good.is_confident(0.5) is True
    assert _detection(None).is_confident(0.5) is False
    with pytest.raises(OnnxModelError):
        Detection(
            bbox=BoundingBox(0, 0, 10, 10), label="0", confidence=1.5, source="unit"
        )
    with pytest.raises(OnnxModelError):
        Detection(bbox=BoundingBox(0, 0, 10, 10), label="", confidence=0.5, source="unit")
    with pytest.raises(OnnxModelError):
        Detection(bbox=BoundingBox(0, 0, 10, 10), label="0", confidence=0.5, source="")


def test_default_class_labels_match_probe() -> None:
    """探针实测 11 类：blank + 0..9。"""
    assert len(DEFAULT_CLASS_LABELS) == 11
    assert DEFAULT_CLASS_LABELS[CTC_BLANK_INDEX] == "<blank>"
    assert DEFAULT_CLASS_LABELS[1:] == tuple(str(d) for d in range(10))


def test_model_info_formula() -> None:
    info = ModelInfo(
        input_name="input1",
        input_shape=(1, 3, 64, "image_wdith"),
        input_dtype="tensor(float)",
        output_name="output",
        output_shape=("Transposeoutput_dim_0", "seq"),
        output_dtype="tensor(int64)",
        num_classes=11,
        height=64,
        width_stride=4,
    )
    assert info.seq_length_formula == "seq = floor(W / 4) + 1"
    assert info.as_dict()["num_classes"] == 11


# ----------------------------------------------------------------- 假 session


def test_detector_with_fake_session_probes_shape() -> None:
    detector = OnnxDetector(MODEL_PATH, session=_FakeSession([0, 1, 1, 0, 2]))
    assert detector.info.input_name == "input1"
    assert detector.info.output_name == "output"
    assert detector.info.height == MODEL_INPUT_HEIGHT
    assert detector.confidence_available is False


def test_detector_preprocess_shape() -> None:
    detector = OnnxDetector(MODEL_PATH, session=_FakeSession([0, 1]))
    tensor = detector.preprocess(_frame(320, 180))
    assert tensor.ndim == 4
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 3
    assert tensor.shape[2] == MODEL_INPUT_HEIGHT
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    seq = tensor.shape[3] // 4 + 1
    assert seq == tensor.shape[3] // 4 + 1


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_detector_ctc_greedy_collapse() -> None:
    """CTC 贪心：去重复、去 blank（detect() 已废弃，这里只校验历史解码逻辑）。"""
    session = _FakeSession([0, 1, 1, 0, 2, 2, 3, 0])
    detector = OnnxDetector(MODEL_PATH, session=session)
    detections = detector.detect(_frame(320, 180))
    assert [d.label for d in detections] == ["0", "1", "2"]
    for det in detections:
        assert det.source == DETECTION_SOURCE_ONNX
        assert det.confidence is None
        assert det.bbox.height == 180
        assert det.bbox.width >= 1


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_detector_decode_text() -> None:
    detector = OnnxDetector(MODEL_PATH, session=_FakeSession([1, 1, 0, 2]))
    assert detector.decode_text(_frame(320, 180)) == "01"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_detector_all_blank_yields_no_detection() -> None:
    detector = OnnxDetector(MODEL_PATH, session=_FakeSession([0] * 40))
    assert detector.detect(_frame(320, 180)) == []


def test_detector_rejects_missing_model() -> None:
    with pytest.raises(OnnxModelError):
        OnnxDetector(ROOT / "data" / "legacy" / "not_exist.onnx")


def test_detector_rejects_bad_confidence_threshold() -> None:
    with pytest.raises(OnnxModelError):
        OnnxDetector(MODEL_PATH, session=_FakeSession([0]), min_confidence=1.5)


# ----------------------------------------------------------------- 真实模型


@needs_model
def test_real_model_probe_matches_documented_values() -> None:
    """探针结论必须与 README 记录一致：输入 [1,3,64,W]、输出 int64、11 类。"""
    detector = OnnxDetector(MODEL_PATH)
    info = detector.info
    assert info.input_name == "input1"
    assert info.input_shape[:3] == (1, 3, 64)
    assert info.output_name == "output"
    assert info.output_dtype == "tensor(int64)"
    assert info.num_classes == 11


@needs_model
@pytest.mark.parametrize("width", [64, 128, 320])
def test_real_model_seq_length_formula(width: int) -> None:
    """实测 seq = W // 4 + 1。"""
    detector = OnnxDetector(MODEL_PATH, enable_confidence=False)
    tensor = detector.preprocess(_frame(width, 180))
    raw = detector.raw_output(tensor)
    seq = int(np.asarray(raw).reshape(-1).shape[0])
    expected = tensor.shape[3] // 4 + 1
    assert seq == expected


@needs_model
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_real_model_returns_structured_detections() -> None:
    """真实模型跑通：输出结构正确，且每条都带 source（bbox 语义已废弃）。"""
    detector = OnnxDetector(MODEL_PATH)
    detections = detector.detect(_frame(320, 180))
    assert isinstance(detections, list)
    for det in detections:
        assert isinstance(det, Detection)
        assert isinstance(det.bbox, BoundingBox)
        assert det.source == DETECTION_SOURCE_ONNX
        assert det.bbox.height == 180
        if det.confidence is not None:
            assert 0.0 <= det.confidence <= 1.0


# ----------------------------------------------------------------- fusion


def test_iou_basic() -> None:
    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(0, 0, 10, 10)
    c = BoundingBox(10, 0, 10, 10)
    assert iou(a, b) == pytest.approx(1.0)
    assert iou(a, c) == pytest.approx(0.0)


def test_fusion_drops_low_confidence() -> None:
    """验收门：低置信结果被丢弃，不进入决策。"""
    fusion = Fusion(FusionConfig(min_confidence=0.5))
    kept = fusion.fuse([_detection(0.9), _detection(0.2), _detection(0.45)])
    assert len(kept) == 1
    assert kept[0].confidence == 0.9
    stats = fusion.stats
    assert stats.received == 3
    assert stats.dropped_low_confidence == 2
    assert stats.kept == 1


def test_fusion_drops_missing_confidence() -> None:
    fusion = Fusion()
    kept = fusion.fuse([_detection(None), _detection(0.8)])
    assert len(kept) == 1
    assert fusion.stats.dropped_missing_confidence == 1


def test_fusion_suppresses_overlapping_same_label() -> None:
    fusion = Fusion()
    kept = fusion.fuse([_detection(0.9, left=0), _detection(0.6, left=0)])
    assert len(kept) == 1
    assert kept[0].confidence == 0.9
    assert fusion.stats.dropped_suppressed == 1


def test_fusion_keeps_different_labels() -> None:
    fusion = Fusion()
    kept = fusion.fuse([_detection(0.9, label="0"), _detection(0.8, label="1")])
    assert len(kept) == 2


def test_fusion_sorts_by_confidence() -> None:
    fusion = Fusion()
    kept = fusion.fuse([_detection(0.6, label="a"), _detection(0.95, label="b")])
    assert [d.label for d in kept] == ["b", "a"]


def test_fusion_marks_source() -> None:
    fusion = Fusion()
    kept = fusion.fuse([_detection(0.9)])
    assert kept[0].source == f"{DETECTION_SOURCE_FUSION}:unit"


def test_fusion_stats_sources() -> None:
    fusion = Fusion()
    fusion.fuse([_detection(0.9), _detection(0.9, label="x")])
    assert fusion.stats.sources == {"unit": 2}


def test_fusion_rejects_bad_config() -> None:
    with pytest.raises(FusionError):
        FusionConfig(min_confidence=1.5)
    with pytest.raises(FusionError):
        FusionConfig(iou_threshold=-0.1)


def test_fusion_fuse_many() -> None:
    fusion = Fusion()
    kept = fusion.fuse_many([[_detection(0.9)], [_detection(0.7, label="2")]])
    assert len(kept) == 2


def test_fusion_low_confidence_never_reaches_input() -> None:
    """硬约束 5：融合后不存在 confidence 缺失或低于阈值的结果。"""
    fusion = Fusion(FusionConfig(min_confidence=0.6))
    raw = [_detection(None), _detection(0.1), _detection(0.55), _detection(0.99)]
    kept = fusion.fuse(raw)
    for det in kept:
        assert det.confidence is not None
        assert det.confidence >= 0.6


# ----------------------------------------------------------------- 模板匹配


def test_template_match_finds_exact_patch() -> None:
    provider = MockCaptureProvider(width=200, height=120)
    frame = provider.grab()
    patch = frame.data[30:50, 40:80]
    template = Template.from_image("probe", patch)
    matcher = TemplateMatcher(min_confidence=0.99)
    hits = matcher.match(frame, template)
    assert hits, "模板必须命中自身位置"
    best = hits[0]
    assert best.source == DETECTION_SOURCE_TEMPLATE
    assert best.label == "probe"
    assert (best.bbox.left, best.bbox.top) == (40, 30)
    assert (best.bbox.width, best.bbox.height) == (40, 20)
    assert best.confidence is not None and best.confidence >= 0.99


def test_template_from_image_shares_frame_gray_conversion() -> None:
    """回归：帧与模板必须走同一个灰度转换。

    曾经帧用加权亮度、模板用三通道算术平均，导致**完全相同的图像**只拿到
    0.99 以下的分数甚至 0 命中（实测 QE/4.png 等 6 张模板全部漏检）。
    """
    frame = _frame(200, 120)
    patch = frame.data[30:50, 40:80]
    template = Template.from_image("probe", patch)
    hits = TemplateMatcher(min_confidence=0.99).match(frame, template)
    assert hits
    assert hits[0].bbox.as_tuple() == (40, 30, 40, 20)
    assert hits[0].confidence is not None and hits[0].confidence >= 0.99


def test_ncc_scores_locates_patch_exactly() -> None:
    """向量化 NCC（积分图 + FFT）必须与原逐点算法等价：贴回原位得分 1.0。"""
    from perception.template import _ncc_scores, _to_gray

    frame = _frame(200, 120)
    patch = frame.data[30:50, 40:80]
    scores = _ncc_scores(_to_gray(frame), to_gray(patch))
    row, col = np.unravel_index(int(scores.argmax()), scores.shape)
    assert (int(row), int(col)) == (30, 40)
    assert float(scores.max()) == pytest.approx(1.0, abs=1e-9)


def test_template_rejects_oversized_template() -> None:
    frame = _frame(100, 100)
    matcher = TemplateMatcher()
    with pytest.raises(TemplateMatchError):
        matcher.match(frame, Template(name="big", data=np.zeros((120, 120), np.float32)))


def test_template_rejects_flat_template() -> None:
    frame = _frame(100, 100)
    matcher = TemplateMatcher()
    with pytest.raises(TemplateMatchError):
        matcher.match(frame, Template(name="flat", data=np.full((10, 10), 5.0, np.float32)))


def test_template_validation() -> None:
    with pytest.raises(TemplateMatchError):
        Template(name="x", data=np.zeros((10, 10, 3), np.float32))
    with pytest.raises(TemplateMatchError):
        Template(name="", data=np.zeros((10, 10), np.float32))
    with pytest.raises(TemplateMatchError):
        TemplateMatcher(min_confidence=1.5)


def test_template_match_all_merges() -> None:
    frame = _frame(200, 120)
    patch = frame.data[10:30, 10:50]
    templates = [
        Template.from_image("a", patch),
        Template.from_image("b", patch),
    ]
    hits = TemplateMatcher(min_confidence=0.99).match_all(frame, templates)
    labels = {h.label for h in hits}
    assert labels == {"a", "b"}


def test_load_templates_rejects_missing_directory() -> None:
    with pytest.raises(TemplateMatchError):
        load_templates(ROOT / "data" / "legacy" / "no_such_templates")


def test_load_templates_rejects_empty_directory() -> None:
    """目录里没有 .png/.bmp 模板文件时必须报错，而不是静默返回空列表。

    用 perception 包目录（只有 .py 与 .md，没有任何图片）而不是 tmp_path：
    本机沙箱下 pytest 的 tmp_path 夹具在创建临时目录时会被拒绝（WinError 5），
    因此只用仓库内真实路径。
    """
    with pytest.raises(TemplateMatchError):
        load_templates(ROOT / "perception")


# ------------------------------------------------- 真实模板 → Mock 帧 → Detection


@needs_templates
def test_real_template_file_loads_and_matches_itself() -> None:
    """真实模板文件必须能解码，且贴回自身位置得分 1.0。

    模板库里的扩展名统一是 .png，但内容既有 BMP（42 4d）也有真 PNG（89 50 4e 47），
    所以解码必须按文件内容判定格式，不能信扩展名。这里两种格式各测一次。
    """
    for relative in ("Slime/stand", "Silver Slime/move_0"):
        path = TEMPLATE_DIR / f"{relative}.png"
        template = Template.from_file(path, name=relative)
        width, height = template.size
        image = load_image(path)
        left, top = 37, 61
        canvas = np.full((top + height + 20, left + width + 20, 3), 40, dtype=np.uint8)
        canvas[top : top + height, left : left + width] = image
        frame = Frame(data=canvas, source="mock", captured_at=0.0)
        detections = TemplateMatcher(min_confidence=0.99).match(frame, template)
        assert detections, f"真实模板 {relative} 必须命中自身位置"
        best = detections[0]
        assert best.bbox.as_tuple() == (left, top, width, height)
        assert best.label == relative
        assert best.source == DETECTION_SOURCE_TEMPLATE
        assert best.confidence is not None and best.confidence >= 0.99


@needs_templates
def test_real_template_produces_template_detection_in_mock_frame() -> None:
    """验收：用 data/legacy/monster_templates/ 的真实图像构造 Mock 帧，
    跑模板匹配，产出真实的 Detection{bbox, class, confidence, source='template'}。"""
    relative = "Orange Mushroom/stand"
    template = Template.from_file(TEMPLATE_DIR / f"{relative}.png", name=relative)
    width, height = template.size
    image = load_image(TEMPLATE_DIR / f"{relative}.png")
    left, top = 150, 90
    canvas = np.full((top + height + 20, left + width + 20, 3), 40, dtype=np.uint8)
    canvas[top : top + height, left : left + width] = image
    frame = Frame(data=canvas, source="mock", captured_at=0.0)

    detections = TemplateMatcher(min_confidence=0.99).match(frame, template)

    assert detections, "真实模板在含自身的 Mock 帧中必须被检出"
    best = detections[0]
    assert isinstance(best, Detection)
    assert best.source == DETECTION_SOURCE_TEMPLATE
    assert best.label == relative
    assert best.bbox.as_tuple() == (left, top, width, height)
    assert best.confidence is not None and 0.99 <= best.confidence <= 1.0
    assert best.is_confident(0.9) is True


@needs_templates
def test_load_templates_is_recursive_and_namespaced() -> None:
    """模板库是两层结构（怪物名/动作名），必须递归加载且名字带目录限定。

    实测 3355 个文件散落在 398 个怪物子目录，根目录一个文件都没有；
    几乎每个目录都有同名的 stand.png / hit.png，不加目录限定会互相覆盖。
    """
    templates = load_templates(TEMPLATE_DIR, limit=40)
    assert len(templates) > 0
    for item in templates:
        assert "/" in item.name, f"模板名必须带目录限定：{item.name}"
        assert item.data.ndim == 2
        assert item.size[0] > 0 and item.size[1] > 0
    assert len({item.name for item in templates}) == len(templates), "模板名必须唯一"


@needs_templates
def test_load_templates_filters_by_qualified_name() -> None:
    """names 过滤必须精确命中"怪物名/动作名"，而不是文件名裸名。"""
    wanted = ("Slime/stand", "Silver Slime/move_0")
    templates = load_templates(TEMPLATE_DIR, names=wanted)
    assert [item.name for item in templates] == list(wanted)
    assert templates[0].size == (29, 12)
    assert templates[1].size == (70, 51)


@needs_templates
def test_load_templates_skips_corrupt_file() -> None:
    """个别损坏文件必须被跳过而不是让整个模板库不可用。

    实测 data/legacy/monster_templates/Angry Frankenroid/attack1_1.png 是 0 字节，
    PIL 也无法识别；这类源数据缺陷不应拖垮加载流程。
    """
    templates = load_templates(TEMPLATE_DIR, names=("Angry Frankenroid/attack1_0",))
    assert len(templates) == 1
    assert templates[0].name == "Angry Frankenroid/attack1_0"


# ------------------------------------------------- image_io（BMP / PNG 解码，不依赖 PIL）


def _encode_bmp(pixels: np.ndarray) -> bytes:
    """把 (h, w, 3) uint8 RGB 编码成 24 位无压缩 BMP，用于测试解码器。"""
    height, width = pixels.shape[0], pixels.shape[1]
    stride = ((width * 3 + 3) // 4) * 4
    rows = []
    for row in pixels[::-1]:
        raw = row[:, ::-1].reshape(-1).tobytes()
        rows.append(raw + b"\x00" * (stride - len(raw)))
    body = b"".join(rows)
    header = (
        b"BM"
        + struct.pack("<IHHI", 54 + len(body), 0, 0, 54)
        + struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, len(body), 2835, 2835, 0, 0)
    )
    return header + body


def test_decode_bmp_roundtrip() -> None:
    pixels = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(4, 3, 3)
    decoded = decode_bmp(_encode_bmp(pixels))
    assert decoded.shape == (4, 3, 3)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, pixels)


def test_decode_bmp_handles_stride_padding() -> None:
    """宽度不是 4 的倍数时，BMP 每行有填充字节，必须跳过。"""
    pixels = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    decoded = decode_bmp(_encode_bmp(pixels))
    assert np.array_equal(decoded, pixels)


def test_decode_bmp_rejects_bad_input() -> None:
    with pytest.raises(ImageIoError):
        decode_bmp(b"")
    with pytest.raises(ImageIoError):
        decode_bmp(b"PNG\x00" + b"\x00" * 60)
    good = _encode_bmp(np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(ImageIoError):
        decode_bmp(good[:20])


def test_decode_bmp_rejects_unsupported_bpp() -> None:
    bad = bytearray(_encode_bmp(np.zeros((2, 2, 3), np.uint8)))
    struct.pack_into("<H", bad, 28, 32)
    with pytest.raises(ImageIoError):
        decode_bmp(bytes(bad))


def test_to_gray_uses_luminance_weights() -> None:
    image = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    gray = to_gray(image)
    assert gray.shape == (1, 3)
    assert gray[0, 0] == pytest.approx(0.299 * 255, abs=1e-3)
    assert gray[0, 1] == pytest.approx(0.587 * 255, abs=1e-3)
    assert gray[0, 2] == pytest.approx(0.114 * 255, abs=1e-3)


def test_load_image_rejects_missing_file() -> None:
    with pytest.raises(ImageIoError):
        load_image(ROOT / "data" / "legacy" / "nope.png")


def _encode_png(pixels: np.ndarray, *, color_type: int = 2) -> bytes:
    """把 (h, w, 3|4) uint8 编码成 8 位非隔行 PNG，用于测试解码器。"""
    height, width = pixels.shape[0], pixels.shape[1]
    if color_type == 6:
        raw = pixels.reshape(-1).tobytes()
    else:
        raw = pixels[:, :, :3].reshape(-1).tobytes()
    rows = []
    stride = width * (4 if color_type == 6 else 3)
    for row in range(height):
        rows.append(b"\x00" + raw[row * stride : (row + 1) * stride])
    body = zlib.compress(b"".join(rows))

    def chunk(name: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + name
            + payload
            + struct.pack(">I", zlib.crc32(name + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        PNG_MAGIC
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", body)
        + chunk(b"IEND", b"")
    )


def test_decode_png_rgb_roundtrip() -> None:
    pixels = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(4, 3, 3)
    decoded = decode_png(_encode_png(pixels))
    assert decoded.shape == (4, 3, 3)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, pixels)


def test_decode_png_rgba_drops_alpha() -> None:
    """RGBA 模板必须解出 RGB：实测模板全部是 RGBA8，且不存在全透明像素。"""
    rgba = np.zeros((3, 5, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    rgba[:, :, 3] = 200
    decoded = decode_png(_encode_png(rgba, color_type=6))
    assert decoded.shape == (3, 5, 3)
    assert np.array_equal(decoded, rgba[:, :, :3])


def test_decode_png_handles_sub_filter() -> None:
    """PNG 每行行首的过滤器类型必须被正确处理。

    实测模板库 2553 张 PNG 全部使用 filter=1（Sub），这里构造 Sub 行验证还原。
    """
    pixels = np.zeros((2, 4, 3), dtype=np.uint8)
    pixels[0] = [[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]]
    pixels[1] = [[11, 21, 31], [41, 51, 61], [71, 81, 91], [101, 111, 121]]
    stride = 12
    rows = []
    for row in range(2):
        line = pixels[row].reshape(-1).tobytes()
        encoded = bytearray(stride)
        for index in range(stride):
            left = line[index - 3] if index >= 3 else 0
            encoded[index] = (line[index] - left) & 0xFF
        rows.append(b"\x01" + bytes(encoded))

    def chunk(name: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + name
            + payload
            + struct.pack(">I", zlib.crc32(name + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", 4, 2, 8, 2, 0, 0, 0)
    raw = PNG_MAGIC + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows)))
    raw += chunk(b"IEND", b"")
    assert np.array_equal(decode_png(raw), pixels)


def test_decode_png_rejects_bad_input() -> None:
    with pytest.raises(ImageIoError):
        decode_png(b"")
    with pytest.raises(ImageIoError):
        decode_png(b"BM" + b"\x00" * 60)
    good = _encode_png(np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(ImageIoError):
        decode_png(good[:20])


def test_decode_png_rejects_unsupported_color_type() -> None:
    """灰度 / 调色板 PNG 一律不支持，避免静默误读。"""
    good = bytearray(_encode_png(np.zeros((2, 2, 3), np.uint8)))
    struct.pack_into(">B", good, 8 + 8 + 9, 3)  # IHDR 的 color_type
    with pytest.raises(ImageIoError):
        decode_png(bytes(good))


@needs_templates
def test_load_image_dispatches_by_magic_not_extension() -> None:
    """格式必须按文件内容判定：同一扩展名下混有 BMP 与 PNG。"""
    assert load_image(TEMPLATE_DIR / "Slime" / "stand.png").shape == (12, 29, 3)
    assert load_image(TEMPLATE_DIR / "Silver Slime" / "move_0.png").shape == (51, 70, 3)


# ------------------------------------------------- detect() 已废弃


def test_detect_is_deprecated() -> None:
    """用户裁定：假 bbox 映射必须标记废弃，调用时给出 DeprecationWarning。"""
    from perception.detector import DEPRECATED_BBOX_MAPPING

    detector = OnnxDetector(MODEL_PATH, session=_FakeSession([0, 1]))
    with pytest.warns(DeprecationWarning, match="bbox"):
        detector.detect(_frame(320, 180))
    assert "废弃" in DEPRECATED_BBOX_MAPPING
