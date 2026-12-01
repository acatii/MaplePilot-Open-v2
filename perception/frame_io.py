"""帧与数组的边界：把 `Frame` 安全地变成 `numpy` 数组。

为什么单独一个模块
==================

2026-11-28 真机事故：探针把 `capture.grab()` 的返回值直接传给 `cv2.imwrite`，
而它返回的是 **`Frame` 对象**（数组在 `frame.data`），于是真机跑到存图那一步直接崩：

    OpenCV error: Bad argument in function 'imwrite'
    Overload resolution failed: img is not a numpy array...

**这个 bug 的性质**：类型标注写的是 `np.ndarray`，实际传的是 `Frame`，
两者都不是 `None`，所以 `if img is not None` 拦不住；静态检查也没报错
（因为函数签名按 `np.ndarray` 写的，调用处传 `Frame` 属于运行期才暴露的错误）。

**教训**：探针的**诊断功能**（存图、算位移）绝不能因为一次类型失误就崩掉整个真机测试。
真机测试要用户开游戏配合，崩溃一次就浪费一次机会。

所以本模块提供两层保护：
1. `as_array` —— 统一把 `Frame` / `ndarray` / `None` 归一成数组或 `None`；
2. `save_frame` —— 保存失败**绝不抛异常**，只返回是否成功并记日志。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Final

import numpy as np

LOGGER = logging.getLogger(__name__)

#: 支持保存的图片扩展名。
SUPPORTED_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp"}
)


def as_array(obj: object) -> np.ndarray | None:
    """把任意"像帧"的东西归一成 `numpy` 数组；做不到就返回 `None`。

    接受三种输入：
    - `numpy.ndarray`：原样返回（但要求非空）；
    - 带 `.data` 属性的对象（如 `capture.provider.Frame`）：取 `.data` 再看；
    - `None` 或其他：返回 `None`。

    为什么不用 `isinstance(obj, Frame)` 直接判类型：
    本模块不该反向依赖 `capture` 包（`scripts` 层用得上，但包内不该有这层耦合）。
    鸭子类型在这里更稳——`Frame` 换实现、换成别的 Provider 的帧类型都能用。
    """
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return obj if obj.size > 0 else None
    data = getattr(obj, "data", None)
    if isinstance(data, np.ndarray):
        return data if data.size > 0 else None
    return None


def describe_frame(obj: object) -> str:
    """给出人类可读的帧描述，用于日志与诊断（不抛异常）。"""
    array = as_array(obj)
    if array is None:
        return f"{type(obj).__name__}（无法转成数组）"
    return f"{type(obj).__name__} shape={array.shape} dtype={array.dtype}"


def save_frame(
    obj: object,
    path: Path | str,
    *,
    logger: logging.Logger | None = None,
) -> bool:
    """把帧保存成图片；**失败绝不抛异常**。

    返回是否真的写成功。失败时记一条 warning，让调用方可以继续跑测试。

    为什么吞掉异常：存图是**诊断辅助**，不是被测逻辑。
    因为存图失败而中断一次真机测试，代价是用户要重新开游戏、重新摆角色。
    宁可少一张证据图，也不能崩掉整场测试。
    """
    log = LOGGER if logger is None else logger
    target = Path(path)
    array = as_array(obj)
    if array is None:
        log.warning("跳过存图（不是有效帧）：%s —— %s", target.name, describe_frame(obj))
        return False

    suffix = target.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_SUFFIXES:
        log.warning("跳过存图（不支持的扩展名 %r）：%s", suffix, target.name)
        return False

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.warning("存图失败（建目录出错）：%s —— %s", target.name, exc)
        return False

    try:
        import cv2  # noqa: PLC0415 - 可选依赖，按需导入
    except ImportError:
        # 没有 cv2 时退回原始数组，至少保留数据。
        try:
            np.save(target.with_suffix(".npy"), array)
        except OSError as exc:
            log.warning("存图失败（npy 兜底也出错）：%s —— %s", target.name, exc)
            return False
        return True

    return _write_with_cv2(cv2, array, target, suffix, log)


def _write_with_cv2(
    cv2: Any,
    array: np.ndarray,
    target: Path,
    suffix: str,
    log: logging.Logger,
) -> bool:
    """用 OpenCV 编码后**自己写文件**，不依赖 `cv2.imwrite`。

    为什么不用 `cv2.imwrite`
    ------------------------
    实测（2026-11-28，本机 OpenCV 5.0.0）：`cv2.imwrite` 对**任何路径**都返回
    False 且不写文件，而同样图像的 `cv2.imencode` 正常返回字节。
    也就是说 `imwrite` 的文件写入路径在这个版本/环境下是坏的。

    这是**环境问题**，但它会让真机证据全部丢失，所以必须绕开：
    用 `imencode` 拿到内存中的编码字节，再用 Python 自己的文件 IO 落盘。
    这样既不依赖 OpenCV 的文件层，也顺带解决了中文路径的兼容问题。

    **通道顺序必须显式转换（2026-11-28 真机事故）**
    ------------------------------------------------

    `cv2.imencode` 按 **BGR** 解释输入数组，而本项目的 `Frame.data` 是 **RGB**
    （见 `capture/provider.py`：`Frame.data` 为 (h, w, 3) 的 uint8 RGB 数组）。

    直接喂进去会把红蓝通道对调，存出来的诊断图**颜色全错**：
    游戏里的黄色角色点在 PNG 里变成蓝色，红色伞变成蓝色伞。

    危害不是"图不好看"，而是**诊断结论会反**：
    看图的人以为识别算法抓错了颜色，实际是存图时通道被调换；
    而所有基于这张图的肉眼判断全部作废。

    所以这里显式做 RGB -> BGR，保证 PNG 里的颜色与人眼在游戏里看到的一致。
    """
    # RGB -> BGR：cv2.imencode 期望 BGR 输入。
    bgr = array[:, :, ::-1] if array.shape[2] == 3 else array
    try:
        encoded, buffer = cv2.imencode(suffix, np.ascontiguousarray(bgr))
    except Exception as exc:  # noqa: BLE001 - 存图绝不能崩掉测试
        log.warning("存图失败（imencode 异常）：%s —— %s", target.name, exc)
        return False
    if not encoded:
        log.warning("存图失败（imencode 返回 False）：%s", target.name)
        return False

    try:
        target.write_bytes(buffer.tobytes())
    except OSError as exc:
        log.warning("存图失败（写文件出错）：%s —— %s", target.name, exc)
        return False
    return True


def frame_shift_px(
    before: object, after: object, *, search: int = 40
) -> float:
    """估计两帧之间的平移量（像素）；无法估计时返回 `nan`。

    与 `save_frame` 一样：**任何输入问题都返回 nan，不抛异常**。
    位移算不出来时调用方应把该步标记为"无法判定"，而不是让整场测试崩掉。
    """
    a = as_array(before)
    b = as_array(after)
    if a is None or b is None:
        return float("nan")
    if a.shape != b.shape:
        return float("nan")

    gray_a = _gray(a)
    gray_b = _gray(b)
    if gray_a is None or gray_b is None:
        return float("nan")

    height, width = gray_a.shape
    cy, cx = height // 2, width // 2
    half_h = min(height // 2 - search, 200)
    half_w = min(width // 2 - search, 200)
    if half_h <= 8 or half_w <= 8:
        return float("nan")
    window_a = gray_a[cy - half_h : cy + half_h, cx - half_w : cx + half_w]
    window_b = gray_b[cy - half_h : cy + half_h, cx - half_w : cx + half_w]

    try:
        import cv2  # noqa: PLC0415 - 可选依赖，按需导入
    except ImportError:
        return _shift_bruteforce(window_a, window_b, search)

    try:
        hann = cv2.createHanningWindow((window_a.shape[1], window_a.shape[0]), cv2.CV_32F)
        (dx, dy), _response = cv2.phaseCorrelate(
            (window_a - window_a.mean()).astype(np.float32),
            (window_b - window_b.mean()).astype(np.float32),
            hann,
        )
    except Exception as exc:  # noqa: BLE001 - 诊断功能不崩测试
        LOGGER.warning("位移估计失败（相位相关异常）：%s", exc)
        return float("nan")
    return float(np.hypot(dx, dy))


def _gray(array: np.ndarray) -> np.ndarray | None:
    """转灰度浮点图；形状不受支持时返回 None。"""
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] >= 3:
        return array[..., :3].astype(np.float32).mean(axis=2)
    if array.ndim == 3 and array.shape[2] == 1:
        return array[..., 0].astype(np.float32)
    return None


def _shift_bruteforce(a: np.ndarray, b: np.ndarray, search: int) -> float:
    """没有 cv2 时的退化实现：粗步长归一化互相关。"""
    a = a - a.mean()
    b = b - b.mean()
    best, best_shift = -1.0, (0, 0)
    for dy in range(-search, search + 1, 4):
        for dx in range(-search, search + 1, 4):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(np.roll(b, dy, axis=0), dx, axis=1)
            denom = float(np.sqrt((a * a).sum() * (shifted * shifted).sum()))
            if denom <= 0:
                continue
            score = float((a * shifted).sum() / denom)
            if score > best:
                best, best_shift = score, (dx, dy)
    return float(np.hypot(*best_shift))


__all__: list[str] = [
    "SUPPORTED_IMAGE_SUFFIXES",
    "as_array",
    "describe_frame",
    "frame_shift_px",
    "save_frame",
]
