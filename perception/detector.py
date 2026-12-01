"""perception/detector.py：加载 A 的 model.onnx，输出 Detection{bbox, class, confidence, source}。

【实测结论 —— 阶段 3 探针记录，见 README.md】
本模型不是目标检测网络（无 bbox / 无 objectness 分支），而是一个
CNN + LSTM + FC 的序列分类器（CRNN / CTC 结构）：

- 输入：name='input1'，shape=[1, 3, 64, 'image_wdith']，dtype=tensor(float)，NCHW。
- 输出：name='output'，shape=['Transposeoutput_dim_0', 'seq']，dtype=tensor(int64)。
  图末尾是 ArgMax，因此**模型直接吐出类别索引，不返回概率**。
- 类别数：11（fc.weight=(11, 768)，fc.bias=(11,)）。
- 序列长度：seq = floor(W / 4) + 1（实测 W=64→17，W=128→33，W=320→81）。

⚠️ 废弃声明（用户裁定，2026-11-03）
------------------------------------------------------------
`detect()` 曾把「bbox」定义为该字符在帧内的横向列区间（按 CTC 时间步对齐得出）、
纵向取整帧高度。该映射**已废弃**：它虽然是由实测结构推导出来的，但对一个已被
证实退化（对输入完全不敏感、恒输出 '7'）的分类器而言，把这个列区间称作 bbox，
等于用一个合法推导去满足接口形状，属于「为了接口而造数据」。

现在的事实是：
- 该模型**不能**做怪物检测（结构上无检测头，行为上对输入不敏感）。
- 因此 `detect()` 被标记为 deprecated，仅为兼容历史调用而保留；
  **不得**把它返回的 bbox 当作真实目标位置使用。
- 阶段 3 的感知主力改为模板匹配（perception/template.py，source='template'）。

置信度：模型不导出概率。若运行环境装有可选的 `onnx` 包，本模块会**在内存中**
把 ArgMax 之前的 logits 张量追加为图输出（不改动磁盘上的模型文件），
据此计算 softmax 得到真实置信度；否则 confidence 为 None，交由 fusion 过滤。
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

from capture.provider import Frame

LOGGER = logging.getLogger(__name__)

DETECTION_SOURCE_ONNX: Final[str] = "onnx"

#: 废弃标记：detect() 的 bbox 是 CTC 时间步的横向列区间，不是目标框。
#: 用户裁定（2026-11-03）：绝不为了接口而造假数据，故标记为废弃。
DEPRECATED_BBOX_MAPPING: Final[str] = (
    "OnnxDetector.detect() 的 bbox 映射已废弃：该模型无检测头且分类头已退化，"
    "返回的 bbox 是 CTC 时间步的横向列区间，不是目标位置。"
    "阶段 3 的感知请使用 perception.template.TemplateMatcher（source='template'）。"
)

#: 探针实测：模型固定输入高度 64。
MODEL_INPUT_HEIGHT: Final[int] = 64
#: 探针实测：宽度下采样倍率 4（seq = W // 4 + 1）。
MODEL_WIDTH_STRIDE: Final[int] = 4
#: CTC 空白类索引。
CTC_BLANK_INDEX: Final[int] = 0
#: 默认类别标签：CTC blank + 0..9，与 11 类输出对应。
DEFAULT_CLASS_LABELS: Final[tuple[str, ...]] = ("<blank>",) + tuple(str(d) for d in range(10))
#: 追加 logits 输出时使用的中间张量名（由 onnx 图结构实测得出）。
LOGITS_TENSOR_NAME: Final[str] = "/Reshape_2_output_0"


class OnnxModelError(RuntimeError):
    """模型加载或推理失败。"""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class BoundingBox:
    """帧内像素包围盒，原点在左上角。"""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        for name, value in (
            ("left", self.left),
            ("top", self.top),
            ("width", self.width),
            ("height", self.height),
        ):
            if not _is_int(value):
                raise OnnxModelError(f"bbox 的 {name} 必须是整数：{value!r}")
        if self.width <= 0 or self.height <= 0:
            raise OnnxModelError(f"bbox 宽高必须为正：{self.width}x{self.height}")
        if self.left < 0 or self.top < 0:
            raise OnnxModelError(f"bbox 原点不能为负：({self.left}, {self.top})")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)


@dataclass(frozen=True)
class Detection:
    """统一感知输出。硬约束 5：必须带 confidence 与 source。"""

    bbox: BoundingBox
    label: str
    confidence: float | None
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise OnnxModelError(f"label 必须是非空字符串：{self.label!r}")
        if not isinstance(self.source, str) or not self.source:
            raise OnnxModelError(f"source 必须是非空字符串：{self.source!r}")
        if self.confidence is not None:
            if not isinstance(self.confidence, (int, float)) or isinstance(self.confidence, bool):
                raise OnnxModelError(f"confidence 必须是数值：{self.confidence!r}")
            if not 0.0 <= float(self.confidence) <= 1.0:
                raise OnnxModelError(f"confidence 必须落在 [0, 1]：{self.confidence}")

    def is_confident(self, threshold: float) -> bool:
        """置信度是否达到阈值；None 一律视为不达标（禁止低置信进入决策）。"""
        return self.confidence is not None and self.confidence >= threshold


@dataclass(frozen=True)
class ModelInfo:
    """探针得到的模型输入输出元数据，用于写入 README 与运行期自检。"""

    input_name: str
    input_shape: tuple[object, ...]
    input_dtype: str
    output_name: str
    output_shape: tuple[object, ...]
    output_dtype: str
    num_classes: int
    height: int
    width_stride: int

    @property
    def seq_length_formula(self) -> str:
        return f"seq = floor(W / {self.width_stride}) + 1"

    def as_dict(self) -> dict[str, object]:
        return {
            "input_name": self.input_name,
            "input_shape": list(self.input_shape),
            "input_dtype": self.input_dtype,
            "output_name": self.output_name,
            "output_shape": list(self.output_shape),
            "output_dtype": self.output_dtype,
            "num_classes": self.num_classes,
            "height": self.height,
            "width_stride": self.width_stride,
        }


def resize_nearest(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    """最近邻缩放（不引入 opencv / PIL 依赖）。"""
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise OnnxModelError(f"待缩放图像维度非法：{array.shape}")
    if target_height <= 0 or target_width <= 0:
        raise OnnxModelError(f"缩放目标尺寸非法：{target_height}x{target_width}")
    src_h, src_w = array.shape[0], array.shape[1]
    if src_h <= 0 or src_w <= 0:
        raise OnnxModelError(f"源图像尺寸非法：{array.shape}")
    y_scale = src_h / target_height
    x_scale = src_w / target_width
    ys = np.clip((np.arange(target_height) * y_scale).astype(np.int64), 0, src_h - 1)
    xs = np.clip((np.arange(target_width) * x_scale).astype(np.int64), 0, src_w - 1)
    return array[ys][:, xs]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class OnnxDetector:
    """ONNX 序列分类器封装。detect() 返回带 confidence 与 source 的 Detection 列表。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        session: object | None = None,
        class_labels: tuple[str, ...] | None = None,
        min_confidence: float = 0.5,
        providers: tuple[str, ...] | None = None,
        enable_confidence: bool = True,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise OnnxModelError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        self._path = Path(model_path)
        self._labels = tuple(class_labels) if class_labels else DEFAULT_CLASS_LABELS
        self._min_confidence = float(min_confidence)
        self._providers = tuple(providers) if providers else ("CPUExecutionProvider",)
        self._logits_session = None
        if session is not None:
            self._session = session
            self._logits_session = None
        else:
            if not self._path.is_file():
                raise OnnxModelError(f"模型文件不存在：{self._path}")
            try:
                self._session = ort.InferenceSession(
                    str(self._path), providers=list(self._providers)
                )
            except Exception as exc:  # onnxruntime 抛的是 C 层异常，统一收敛
                raise OnnxModelError(f"加载 ONNX 失败：{self._path}：{exc}") from exc
            if enable_confidence:
                self._logits_session = self._build_logits_session()
        self._info = self._probe()

    # ------------------------------------------------------------------ 探针

    def _probe(self) -> ModelInfo:
        try:
            inputs = self._session.get_inputs()
            outputs = self._session.get_outputs()
        except AttributeError as exc:
            raise OnnxModelError(f"session 缺少 get_inputs/get_outputs：{exc}") from exc
        if len(inputs) != 1:
            raise OnnxModelError(f"模型输入必须唯一，实际 {len(inputs)} 个")
        if not outputs:
            raise OnnxModelError("模型没有输出")
        inp = inputs[0]
        out = outputs[0]
        shape = tuple(inp.shape)
        if len(shape) != 4:
            raise OnnxModelError(f"输入必须是 4 维 NCHW，实际 {shape}")
        height = shape[2]
        if not _is_int(height):
            raise OnnxModelError(f"输入高度必须是固定整数，实际 {height!r}")
        return ModelInfo(
            input_name=str(inp.name),
            input_shape=shape,
            input_dtype=str(inp.type),
            output_name=str(out.name),
            output_shape=tuple(out.shape),
            output_dtype=str(out.type),
            num_classes=len(self._labels),
            height=int(height),
            width_stride=MODEL_WIDTH_STRIDE,
        )

    def _build_logits_session(self) -> object | None:
        """在内存中把 ArgMax 前的 logits 追加为输出；缺少 onnx 时返回 None。"""
        try:
            import onnx
            from onnx import helper
        except ImportError:
            LOGGER.info("未安装可选依赖 onnx，置信度将不可用（confidence=None）")
            return None
        try:
            model = onnx.load(str(self._path))
            names = {value_info.name for value_info in model.graph.output}
            if LOGITS_TENSOR_NAME in names:
                return None
            value_info = helper.ValueInfoProto()
            value_info.name = LOGITS_TENSOR_NAME
            model.graph.output.append(value_info)
            serialized = model.SerializeToString()
            return ort.InferenceSession(serialized, providers=list(self._providers))
        except Exception as exc:
            LOGGER.warning("构造 logits 会话失败，置信度不可用：%s", exc)
            return None

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    @property
    def confidence_available(self) -> bool:
        return self._logits_session is not None

    # ------------------------------------------------------------------ 推理

    def preprocess(self, frame: Frame) -> np.ndarray:
        """帧 → (1, 3, 64, W) 的 float32 NCHW 张量，取值归一化到 [0, 1]。"""
        array = np.asarray(frame.data)
        height, width = array.shape[0], array.shape[1]
        if height <= 0 or width <= 0:
            raise OnnxModelError(f"帧尺寸非法：{array.shape}")
        seq = max(int(width * MODEL_INPUT_HEIGHT / height), MODEL_WIDTH_STRIDE + 1)
        target_w = MODEL_WIDTH_STRIDE * (seq - 1)
        resized = resize_nearest(array, MODEL_INPUT_HEIGHT, target_w)
        chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
        return chw[np.newaxis, ...]

    def raw_output(self, tensor: np.ndarray) -> np.ndarray:
        """跑一次推理，返回 int64 类别索引序列。"""
        try:
            outputs = self._session.run(None, {self._info.input_name: tensor})
        except Exception as exc:
            raise OnnxModelError(f"ONNX 推理失败：{exc}") from exc
        if not outputs:
            raise OnnxModelError("ONNX 推理未返回任何输出")
        return np.asarray(outputs[0])

    def _probabilities(self, tensor: np.ndarray, seq: int) -> np.ndarray | None:
        if self._logits_session is None:
            return None
        try:
            # 只请求追加的 logits 输出；索引 0 仍然是原来的 int64 output。
            outputs = self._logits_session.run(
                [LOGITS_TENSOR_NAME], {self._info.input_name: tensor}
            )
        except Exception as exc:
            LOGGER.warning("logits 推理失败，置信度降级为 None：%s", exc)
            return None
        logits = np.asarray(outputs[0])
        if logits.size != seq * self._info.num_classes:
            LOGGER.warning(
                "logits 形状 %s 与 (seq=%d, classes=%d) 不符，置信度降级为 None",
                logits.shape,
                seq,
                self._info.num_classes,
            )
            return None
        return _softmax(logits.reshape(seq, self._info.num_classes).astype(np.float64))

    def detect(self, frame: Frame) -> list[Detection]:
        """帧 → Detection 列表（CTC 贪心解码）。

        .. deprecated::
            本方法返回的 bbox 是 CTC 时间步的**横向列区间**，不是目标检测框。
            该模型已被探针证实为退化的分类器（无检测头、对输入不敏感），
            因此这个 bbox 映射按用户裁定**废弃**，仅为兼容历史调用而保留。
            任何消费方**不得**把该 bbox 当作真实目标位置使用。
            阶段 3 的感知请改用 `perception.template.TemplateMatcher`（source='template'）。
        """
        warnings.warn(DEPRECATED_BBOX_MAPPING, DeprecationWarning, stacklevel=2)
        tensor = self.preprocess(frame)
        raw = self.raw_output(tensor)
        indices = raw.reshape(-1)
        seq = int(indices.shape[0])
        if seq <= 0:
            return []
        probs = self._probabilities(tensor, seq)
        frame_width = int(frame.width)
        step_width = frame_width / seq
        detections: list[Detection] = []
        previous = -1
        for step in range(seq):
            index = int(indices[step])
            if index == previous:
                continue
            previous = index
            if index == CTC_BLANK_INDEX:
                continue
            left = int(round(step * step_width))
            right = int(round((step + 1) * step_width))
            width = max(right - left, 1)
            if left >= frame_width:
                left = frame_width - 1
                width = 1
            confidence = None
            if probs is not None and index < probs.shape[1]:
                confidence = float(probs[step, index])
            label = self._labels[index] if index < len(self._labels) else f"class_{index}"
            box_width = min(width, frame_width - left)
            detections.append(
                Detection(
                    bbox=BoundingBox(
                        left=left,
                        top=0,
                        width=box_width,
                        height=int(frame.height),
                    ),
                    label=label,
                    confidence=confidence,
                    source=DETECTION_SOURCE_ONNX,
                )
            )
        return detections

    def decode_text(self, frame: Frame) -> str:
        """把 detect() 的结果拼成文本（便于自检与冒烟输出）。

        .. deprecated::
            依赖已废弃的 detect()，同样不得用于真实感知。
        """
        detections = self.detect(frame)
        return "".join(det.label for det in detections if det.label != "<blank>")
