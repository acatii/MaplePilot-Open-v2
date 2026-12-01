"""perception/template.py：模板匹配，输出与 detector 同结构的 Detection。

模板匹配是阶段 3 的**主力**感知源（ONNX 模型已被探针证实退化，见 detector.py）。

- 只做归一化互相关（NCC），不引入 opencv / PIL。
- 模板由调用方显式传入或显式指定目录，禁止硬编码本机路径（项目规则 禁止 5）。
- 帧与模板使用**同一个**灰度转换函数（perception.image_io.to_gray），
  两边转换不一致会让完全相同的图像拿到 0 分，这是实测踩过的坑。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from capture.provider import Frame
from perception.detector import BoundingBox, Detection
from perception.image_io import ImageIoError, load_image, to_gray

LOGGER = logging.getLogger(__name__)

DETECTION_SOURCE_TEMPLATE: Final[str] = "template"

#: 模板文件候选扩展名。注意：仅用于筛选文件名，
#: 真实格式按文件内容判定（data/legacy/monster_templates/ 下 .png 实际是 BMP）。
TEMPLATE_SUFFIXES: Final[tuple[str, ...]] = (".png", ".bmp")


class TemplateMatchError(RuntimeError):
    """模板参数非法或匹配失败。"""


def _to_gray(frame: Frame) -> np.ndarray:
    """帧 → 灰度 float32。必须与模板侧使用同一转换，否则相同图像会失配。"""
    return to_gray(np.asarray(frame.data))


def _box_sum(integral: np.ndarray, height: int, width: int) -> np.ndarray:
    """积分图 → 所有 height×width 滑窗的和。"""
    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def _ncc_scores(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """归一化互相关（NCC）分数图。

    积分图求窗口均值/方差、FFT 求互相关，把逐点滑窗的 O(H·W·h·w)
    降到 O(H·W·log(H·W))。实测（1280×720 帧 + 28×18 模板）：
    逐点纯 Python 26.49 s/次 → 本实现 0.24 s/次。
    """
    height, width = image.shape
    th, tw = template.shape
    out_h, out_w = height - th + 1, width - tw + 1
    img = np.asarray(image, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    centered = tpl - float(tpl.mean())
    tpl_norm = float(np.sqrt(float((centered * centered).sum())))
    if tpl_norm < 1e-6:
        raise TemplateMatchError("模板方差为 0，无法匹配")
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(img, axis=0), axis=1)
    integral2 = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral2[1:, 1:] = np.cumsum(np.cumsum(img * img, axis=0), axis=1)
    count = th * tw
    mean = _box_sum(integral, th, tw) / count
    variance = np.maximum(_box_sum(integral2, th, tw) / count - mean * mean, 0.0)
    fft_h, fft_w = height + th - 1, width + tw - 1
    frame_fft = np.fft.rfft2(img, (fft_h, fft_w))
    tpl_fft = np.fft.rfft2(centered[::-1, ::-1], (fft_h, fft_w))
    correlation = np.fft.irfft2(frame_fft * tpl_fft, (fft_h, fft_w))
    numerator = correlation[th - 1 : th - 1 + out_h, tw - 1 : tw - 1 + out_w]
    # 局部标准差 = sqrt(count * variance)，漏掉 count 会让分数整体虚高/虚低。
    denominator = np.sqrt(variance * count) * tpl_norm
    scores = np.full((out_h, out_w), -1.0, dtype=np.float64)
    valid = denominator > 1e-9
    scores[valid] = numerator[valid] / denominator[valid]
    return scores


@dataclass(frozen=True)
class Template:
    """一张灰度模板。"""

    name: str
    data: np.ndarray

    def __post_init__(self) -> None:
        array = np.asarray(self.data)
        if array.ndim != 2:
            raise TemplateMatchError(f"模板必须是二维灰度图，实际 {array.shape}")
        if array.shape[0] <= 0 or array.shape[1] <= 0:
            raise TemplateMatchError(f"模板尺寸非法：{array.shape}")
        if not isinstance(self.name, str) or not self.name:
            raise TemplateMatchError(f"模板名必须是非空字符串：{self.name!r}")
        object.__setattr__(self, "data", array.astype(np.float32))

    @classmethod
    def from_image(cls, name: str, image: np.ndarray) -> Template:
        """从 RGB（或已灰度）图像构造模板，灰度转换与帧侧完全一致。"""
        array = np.asarray(image)
        if array.ndim not in (2, 3):
            raise TemplateMatchError(f"图像维度非法：{array.shape}")
        try:
            gray = to_gray(array)
        except ImageIoError as exc:
            raise TemplateMatchError(f"图像无法转灰度：{array.shape}：{exc}") from exc
        return cls(name=name, data=gray)

    @classmethod
    def from_file(cls, path: str | Path, *, name: str | None = None) -> Template:
        """从模板文件构造模板；格式按文件内容判定，不信任扩展名。

        name 留空时取文件名（不含扩展名）。真实模板库里 398 个怪物目录中
        存在大量同名文件（几乎每个目录都有 stand.png / hit.png），
        因此批量加载时必须由调用方传入带目录的限定名，否则名字会互相覆盖。
        """
        file_path = Path(path)
        try:
            image = load_image(file_path)
        except ImageIoError as exc:
            raise TemplateMatchError(f"模板文件无法解码：{file_path}：{exc}") from exc
        return cls.from_image(name=name or file_path.stem, image=image)

    @property
    def size(self) -> tuple[int, int]:
        """(宽, 高)。"""
        return int(self.data.shape[1]), int(self.data.shape[0])


def load_templates(
    directory: str | Path,
    *,
    suffixes: Sequence[str] = TEMPLATE_SUFFIXES,
    limit: int | None = None,
    names: Sequence[str] | None = None,
) -> list[Template]:
    """递归加载目录下的模板文件，按相对路径排序返回。

    真实模板库是**两层**结构：data/legacy/monster_templates/<怪物名>/<动作>.png。
    实测 3355 个文件散落在 398 个怪物子目录里，根目录一个文件都没有，
    因此必须递归；同时模板名用 "怪物名/动作名" 限定（如 "Slime/stand"），
    否则 398 个目录里的同名 stand.png / hit.png 会互相覆盖。

    limit 用于只加载前 N 个（全量解码 3355 个文件约需 3 分钟，单元测试不应全量加载）。
    names 用于只加载指定限定名（如 ("Slime/stand", "Snail/hit")），便于精确测试。

    无法解码的个别文件（实测存在 1 个 0 字节损坏文件）会记录 WARNING 并跳过，
    避免一个坏文件让整个模板库不可用；但一个都没加载成功时仍然抛错。
    """
    root = Path(directory)
    if not root.is_dir():
        raise TemplateMatchError(f"模板目录不存在：{root}")
    if limit is not None and limit <= 0:
        raise TemplateMatchError(f"limit 必须为正：{limit}")
    suffix_set = tuple(str(item).lower() for item in suffixes)
    wanted_names = None if names is None else tuple(str(item) for item in names)
    candidates = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffix_set
    )
    if wanted_names is not None:
        selected = {
            path.relative_to(root).with_suffix("").as_posix(): path for path in candidates
        }
        candidates = [selected[name] for name in wanted_names if name in selected]
    if not candidates:
        raise TemplateMatchError(f"模板目录中没有可加载的模板文件：{root}")
    if limit is not None:
        candidates = candidates[:limit]
    templates: list[Template] = []
    skipped: list[str] = []
    for path in candidates:
        qualified = path.relative_to(root).with_suffix("").as_posix()
        try:
            templates.append(Template.from_file(path, name=qualified))
        except TemplateMatchError as exc:
            LOGGER.warning("跳过无法解码的模板文件 %s：%s", path, exc)
            skipped.append(qualified)
    if not templates:
        raise TemplateMatchError(f"模板目录中没有可加载的模板文件：{root}（全部解码失败）")
    if skipped:
        LOGGER.warning("共跳过 %d 个无法解码的模板文件：%s", len(skipped), skipped)
    LOGGER.info("已加载 %d 个模板：%s", len(templates), [item.name for item in templates][:20])
    return templates


class TemplateMatcher:
    """NCC 模板匹配。"""

    def __init__(self, *, min_confidence: float = 0.8) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise TemplateMatchError(f"min_confidence 必须落在 [0, 1]：{min_confidence}")
        self._min_confidence = float(min_confidence)

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    def match(self, frame: Frame, template: Template) -> list[Detection]:
        """在帧内滑动匹配一个模板，返回超过阈值的全部命中。"""
        image = _to_gray(frame)
        height, width = image.shape
        th, tw = template.data.shape
        if th > height or tw > width:
            raise TemplateMatchError(f"模板 {tw}x{th} 大于帧 {width}x{height}")
        scores = _ncc_scores(image, template.data)
        hits = np.argwhere(scores >= self._min_confidence)
        detections = [
            Detection(
                bbox=BoundingBox(left=int(x), top=int(y), width=tw, height=th),
                label=template.name,
                # 浮点/FFT 累加会给出略超出 [0, 1] 的值，必须夹紧。
                confidence=min(max(float(scores[y, x]), 0.0), 1.0),
                source=DETECTION_SOURCE_TEMPLATE,
            )
            for y, x in hits
        ]
        detections.sort(key=lambda item: float(item.confidence or 0.0), reverse=True)
        return detections

    def match_all(self, frame: Frame, templates: Sequence[Template]) -> list[Detection]:
        """对一组模板逐一匹配并合并结果。"""
        results: list[Detection] = []
        for template in templates:
            results.extend(self.match(frame, template))
        results.sort(key=lambda item: float(item.confidence or 0.0), reverse=True)
        return results
