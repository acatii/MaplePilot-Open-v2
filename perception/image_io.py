"""perception/image_io.py：极简图像解码（BMP + PNG），用于加载模板图像。

为什么需要它：
- 项目禁止在 capture 内引入第三方截图库；这里同样不引入 PIL/opencv，
  只用标准库 struct / zlib + numpy 解析，保证依赖面不扩大。
- 模板文件的扩展名不可信：实测 data/legacy/monster_templates/ 下
  既有 42 4d（BMP）也有 89 50 4e 47（真 PNG），两者扩展名都是 .png。
  因此格式一律按**文件内容魔数**判定，不按扩展名。

本模块只做「文件 → RGB ndarray」，不做匹配、不做决策。
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Final

import numpy as np

#: BMP 文件魔数。
BMP_MAGIC: Final[bytes] = b"BM"
#: PNG 文件魔数（8 字节签名）。
PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"

#: 只支持 24 位真彩色（BI_RGB，无压缩）。
SUPPORTED_BPP: Final[int] = 24
#: BI_RGB，无压缩。
SUPPORTED_COMPRESSION: Final[int] = 0
#: 文件头 14 字节 + DIB 头最小 40 字节 = 像素数据最小偏移。
MIN_DATA_OFFSET: Final[int] = 54

#: PNG 只支持 8 位通道。
SUPPORTED_PNG_BIT_DEPTH: Final[int] = 8
#: PNG 颜色类型：2=RGB，6=RGBA。灰度/调色板一律不支持，避免静默误读。
SUPPORTED_PNG_COLOR_TYPES: Final[tuple[int, ...]] = (2, 6)
#: PNG 只支持非隔行（interlace=0）。
SUPPORTED_PNG_INTERLACE: Final[int] = 0

#: PNG 每行行首的过滤器类型：0 None / 1 Sub / 2 Up / 3 Average / 4 Paeth。
_PNG_FILTER_NONE: Final[int] = 0
_PNG_FILTER_SUB: Final[int] = 1
_PNG_FILTER_UP: Final[int] = 2
_PNG_FILTER_AVERAGE: Final[int] = 3
_PNG_FILTER_PAETH: Final[int] = 4
_PNG_MAX_FILTER: Final[int] = 4


class ImageIoError(RuntimeError):
    """图像文件格式非法或无法解码。"""


def _read_uint32(raw: bytes, offset: int) -> int:
    return int(struct.unpack_from("<I", raw, offset)[0])


def _read_int32(raw: bytes, offset: int) -> int:
    return int(struct.unpack_from("<i", raw, offset)[0])


def _read_uint16(raw: bytes, offset: int) -> int:
    return int(struct.unpack_from("<H", raw, offset)[0])


def decode_bmp(raw: bytes) -> np.ndarray:
    """把 24 位无压缩 BMP 字节解码成 (height, width, 3) 的 uint8 RGB 数组。"""
    if not raw:
        raise ImageIoError("BMP 内容为空")
    if raw[:2] != BMP_MAGIC:
        head = raw[:2].hex()
        raise ImageIoError(f"不是 BMP 文件（文件头 {head}，期望 42 4d）")
    if len(raw) < MIN_DATA_OFFSET:
        raise ImageIoError(f"BMP 过短：{len(raw)} 字节，至少需要 {MIN_DATA_OFFSET}")
    data_offset = _read_uint32(raw, 10)
    width = _read_int32(raw, 18)
    height = _read_int32(raw, 22)
    bpp = _read_uint16(raw, 28)
    compression = _read_uint32(raw, 30)
    if bpp != SUPPORTED_BPP:
        raise ImageIoError(f"只支持 24 位 BMP，实际 {bpp} 位")
    if compression != SUPPORTED_COMPRESSION:
        raise ImageIoError(f"只支持无压缩 BMP，实际 compression={compression}")
    if width <= 0:
        raise ImageIoError(f"BMP 宽度非法：{width}")
    if height == 0:
        raise ImageIoError("BMP 高度非法：0")
    if data_offset < MIN_DATA_OFFSET or data_offset > len(raw):
        raise ImageIoError(f"BMP 像素数据偏移非法：{data_offset}")
    top_down = height < 0
    rows = abs(height)
    stride = ((width * 3 + 3) // 4) * 4
    body = raw[data_offset:]
    need = stride * rows
    if len(body) < need:
        raise ImageIoError(f"BMP 像素数据不足：需要 {need} 字节，实际 {len(body)}")
    grid = np.frombuffer(body[:need], dtype=np.uint8).reshape(rows, stride)
    pixels = grid[:, : width * 3].reshape(rows, width, 3)
    if not top_down:
        pixels = pixels[::-1]
    return np.ascontiguousarray(pixels[:, :, ::-1])


def _paeth_predictor(left: int, above: int, upper_left: int) -> int:
    """PNG 规范定义的 Paeth 预测器。"""
    estimate = left + above - upper_left
    dist_left = abs(estimate - left)
    dist_above = abs(estimate - above)
    dist_upper_left = abs(estimate - upper_left)
    if dist_left <= dist_above and dist_left <= dist_upper_left:
        return left
    if dist_above <= dist_upper_left:
        return above
    return upper_left


def _unfilter_png_rows(
    body: bytes, width: int, height: int, bytes_per_pixel: int
) -> np.ndarray:
    """把 PNG 解压后的扫描行还原成 (height, width, bytes_per_pixel) 的 uint8 数组。"""
    stride = width * bytes_per_pixel
    expected = (stride + 1) * height
    if len(body) < expected:
        raise ImageIoError(f"PNG 像素数据不足：需要 {expected} 字节，实际 {len(body)}")
    restored = np.zeros((height, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.int32)
    position = 0
    for row in range(height):
        filter_type = body[position]
        position += 1
        line = np.frombuffer(body, dtype=np.uint8, count=stride, offset=position).astype(
            np.int32
        )
        position += stride
        if filter_type == _PNG_FILTER_NONE:
            current = line
        elif filter_type == _PNG_FILTER_SUB:
            current = line.copy()
            for index in range(bytes_per_pixel, stride):
                current[index] = (current[index] + current[index - bytes_per_pixel]) & 0xFF
        elif filter_type == _PNG_FILTER_UP:
            current = (line + previous) & 0xFF
        elif filter_type == _PNG_FILTER_AVERAGE:
            current = line.copy()
            for index in range(stride):
                left = int(current[index - bytes_per_pixel]) if index >= bytes_per_pixel else 0
                current[index] = (current[index] + ((left + int(previous[index])) // 2)) & 0xFF
        elif filter_type == _PNG_FILTER_PAETH:
            current = line.copy()
            for index in range(stride):
                left = int(current[index - bytes_per_pixel]) if index >= bytes_per_pixel else 0
                above = int(previous[index])
                upper_left = (
                    int(previous[index - bytes_per_pixel]) if index >= bytes_per_pixel else 0
                )
                current[index] = (
                    current[index] + _paeth_predictor(left, above, upper_left)
                ) & 0xFF
        else:
            raise ImageIoError(f"PNG 行过滤器类型非法：{filter_type}")
        restored[row] = current.astype(np.uint8)
        previous = restored[row].astype(np.int32)
    return restored.reshape(height, width, bytes_per_pixel)


def decode_png(raw: bytes) -> np.ndarray:
    """把 8 位 RGB/RGBA 非隔行 PNG 字节解码成 (height, width, 3) 的 uint8 RGB 数组。

    alpha 通道会被丢弃：实测模板中不存在全透明像素（全局最小 alpha = 17），
    因此不做任何背景合成——合成会凭空造出一个背景色，属于造假数据。
    """
    if not raw:
        raise ImageIoError("PNG 内容为空")
    if raw[:8] != PNG_MAGIC:
        head = raw[:8].hex(" ")
        raise ImageIoError(f"不是 PNG 文件（文件头 {head}）")
    position = 8
    header: bytes | None = None
    compressed: list[bytes] = []
    while position + 8 <= len(raw):
        length = int(struct.unpack_from(">I", raw, position)[0])
        chunk_type = raw[position + 4 : position + 8]
        start = position + 8
        end = start + length
        if end > len(raw):
            raise ImageIoError(f"PNG 块 {chunk_type!r} 越界：需要到 {end}，实际 {len(raw)}")
        chunk = raw[start:end]
        position = end + 4
        if chunk_type == b"IHDR":
            header = chunk
        elif chunk_type == b"IDAT":
            compressed.append(chunk)
        elif chunk_type == b"IEND":
            break
    if header is None or len(header) < 13:
        raise ImageIoError("PNG 缺少 IHDR 头")
    width, height, depth, color_type, compression, filter_method, interlace = (
        int(value) for value in struct.unpack_from(">IIBBBBB", header, 0)
    )
    if width <= 0 or height <= 0:
        raise ImageIoError(f"PNG 尺寸非法：{width}x{height}")
    if depth != SUPPORTED_PNG_BIT_DEPTH:
        raise ImageIoError(f"PNG 只支持 8 位通道，实际 {depth} 位")
    if color_type not in SUPPORTED_PNG_COLOR_TYPES:
        raise ImageIoError(f"PNG 只支持颜色类型 {SUPPORTED_PNG_COLOR_TYPES}，实际 {color_type}")
    if compression != 0 or filter_method != 0:
        raise ImageIoError(f"PNG 压缩/过滤方法非法：{compression}/{filter_method}")
    if interlace != SUPPORTED_PNG_INTERLACE:
        raise ImageIoError(f"PNG 不支持隔行扫描，实际 interlace={interlace}")
    if not compressed:
        raise ImageIoError("PNG 缺少 IDAT 数据块")
    try:
        body = zlib.decompress(b"".join(compressed))
    except zlib.error as exc:
        raise ImageIoError(f"PNG IDAT 解压失败：{exc}") from exc
    bytes_per_pixel = 4 if color_type == 6 else 3
    pixels = _unfilter_png_rows(body, width, height, bytes_per_pixel)
    # 丢弃 alpha：不做背景合成，避免凭空造像素。
    # 需要 alpha 的调用方请用 decode_png_rgba（保留第 4 通道）。
    return np.ascontiguousarray(pixels[:, :, :3])


def decode_png_rgba(raw: bytes) -> np.ndarray:
    """解码 PNG，**保留 alpha 通道**，返回 (height, width, 4) 的 RGBA 数组。

    为什么单独提供一个函数
    ----------------------
    `decode_png` 会主动丢弃 alpha（"不做背景合成，避免凭空造像素"）。
    这对怪物模板是对的——模板都是不透明图，合成反而引入猜测。

    但**小地图 canvas 必须保留 alpha**：实测 101000000 的 canvas 有
    66.1% 像素完全透明，这些区域在游戏里显示的是背后的场景。
    丢弃 alpha 会把它们变成黑色，直接污染模板匹配。

    实测（2026-11-29）：丢弃 alpha 时匹配 NCC=0.754，
    保留 alpha 并用掩码屏蔽透明区后 NCC=0.758，且峰值更尖锐。
    """
    if raw[:8] != PNG_MAGIC:
        head = raw[:8].hex(" ")
        raise ImageIoError(f"不是 PNG 文件（文件头 {head}）")
    position = 8
    header: bytes | None = None
    compressed: list[bytes] = []
    while position + 8 <= len(raw):
        length = int(struct.unpack_from(">I", raw, position)[0])
        chunk_type = raw[position + 4 : position + 8]
        start = position + 8
        end = start + length
        if end > len(raw):
            raise ImageIoError(f"PNG 块 {chunk_type!r} 越界")
        chunk = raw[start:end]
        position = end + 4
        if chunk_type == b"IHDR":
            header = chunk
        elif chunk_type == b"IDAT":
            compressed.append(chunk)
        elif chunk_type == b"IEND":
            break
    if header is None or len(header) < 13:
        raise ImageIoError("PNG 缺少 IHDR 头")
    width, height, depth, color_type, compression, filter_method, interlace = (
        int(value) for value in struct.unpack_from(">IIBBBBB", header, 0)
    )
    if width <= 0 or height <= 0:
        raise ImageIoError(f"PNG 尺寸非法：{width}x{height}")
    if depth != SUPPORTED_PNG_BIT_DEPTH:
        raise ImageIoError(f"PNG 只支持 8 位通道，实际 {depth} 位")
    if color_type not in SUPPORTED_PNG_COLOR_TYPES:
        raise ImageIoError(f"PNG 只支持颜色类型 {SUPPORTED_PNG_COLOR_TYPES}，实际 {color_type}")
    if not compressed:
        raise ImageIoError("PNG 缺少 IDAT 数据块")
    try:
        body = zlib.decompress(b"".join(compressed))
    except zlib.error as exc:
        raise ImageIoError(f"PNG IDAT 解压失败：{exc}") from exc
    bytes_per_pixel = 4 if color_type == 6 else 3
    pixels = _unfilter_png_rows(body, width, height, bytes_per_pixel)
    if color_type == 6:
        return np.ascontiguousarray(pixels)
    # RGB 输入补一个全不透明的 alpha 通道，保持返回类型统一
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = pixels[:, :, :3]
    rgba[:, :, 3] = 255
    return rgba


def load_image(path: str | Path) -> np.ndarray:
    """加载一张图片，返回 (height, width, 3) 的 uint8 RGB 数组。

    按文件内容（而非扩展名）判定格式：data/legacy/monster_templates/ 下的文件
    扩展名统一是 .png，但实测内容既有 BMP（42 4d）也有 PNG（89 50 4e 47）。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageIoError(f"图片文件不存在：{file_path}")
    raw = file_path.read_bytes()
    if raw[:2] == BMP_MAGIC:
        return decode_bmp(raw)
    if raw[:8] == PNG_MAGIC:
        return decode_png(raw)
    raise ImageIoError(
        f"暂不支持的图片格式：{file_path.name}"
        f"（文件头 {raw[:8].hex(' ')}，当前只支持 BMP 与 8 位 PNG）"
    )


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB → 灰度（加权亮度），返回 float32。"""
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ImageIoError(f"无法转灰度的图像形状：{array.shape}")
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.asarray(array[..., :3], dtype=np.float32) @ weights
