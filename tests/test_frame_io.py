"""帧与数组边界的测试（2026-11-28 真机事故回归）。

事故经过
========

老板跑 `--scene walk`，倒计时与前台校验都通过，但**还没按键**就崩了：

    OpenCV error: Bad argument in function 'imwrite'
    Overload resolution failed: img is not a numpy array...

根因：`capture.grab()` 返回的是 **`Frame` 对象**（数组在 `.data`），
而探针把对象直接传给了 `cv2.imwrite`。

**为什么之前的测试没抓到**：探针测试只测了位移检测器（传的是裸数组），
从没测过"用真实 Frame 对象走一遍存图"。这是测试覆盖的真实盲区。

本文件的作用：把"存图/算位移遇到 Frame 对象"这个组合固定成回归测试。
"""
from __future__ import annotations

import numpy as np
import pytest

from capture.provider import Frame
from perception.frame_io import (
    as_array,
    describe_frame,
    frame_shift_px,
    save_frame,
)


def _make_frame(height: int = 120, width: int = 160, seed: int = 7) -> Frame:
    """构造一张有纹理的假帧（纯色图无法测位移）。"""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    data = cv2.GaussianBlur(noise, (5, 5), 0)
    return Frame(data=data, source="mock", captured_at=0.0)


# ---------------------------------------------------------------- 事故复现


def test_save_frame_accepts_frame_object(tmp_path) -> None:
    """**事故回归**：把 Frame 对象直接交给 save_frame 必须成功。

    这正是老板真机崩溃的那条路径。
    """
    frame = _make_frame()
    target = tmp_path / "shot.png"
    assert save_frame(frame, target) is True
    assert target.exists(), "Frame 对象应能被正确保存"
    assert target.stat().st_size > 0


def test_raw_cv2_imwrite_fails_on_frame_object(tmp_path) -> None:
    """反向证明：直接传 Frame 给 cv2.imwrite 不会成功（事故根因）。

    这条测试存在的意义是**记录根因**，防止有人日后"简化"成直接 imwrite。

    注意断言方式：OpenCV 对非数组入参可能**抛异常**（老板真机看到的
    `Overload resolution failed`），也可能**静默返回 False**（本机实测）。
    两种都算"没写成功"，所以断言"没有产出有效文件"，而不是断言某种异常类型。
    """
    cv2 = pytest.importorskip("cv2")
    frame = _make_frame()
    target = tmp_path / "bad.png"
    try:
        result = cv2.imwrite(str(target), frame)
    except Exception:  # noqa: BLE001 - 这里就是要接受 OpenCV 的各种拒绝方式
        return  # 抛异常 = 拒绝，符合预期
    assert result is False or not target.exists(), (
        "cv2.imwrite 居然成功保存了 Frame 对象；"
        "说明事故根因的判断需要重新核实"
    )


def test_frame_shift_px_accepts_frame_objects() -> None:
    """**事故回归**：位移估计也必须能吃 Frame 对象。"""
    frame = _make_frame()
    shift = frame_shift_px(frame, frame)
    assert not np.isnan(shift), "同一帧的位移必须是 0 而不是 nan"
    assert shift == pytest.approx(0.0, abs=0.5)


def test_frame_shift_px_detects_movement() -> None:
    """整体平移的帧必须测得出位移。"""
    frame = _make_frame()
    shifted = Frame(
        data=np.roll(frame.data, 8, axis=1), source="mock", captured_at=0.1
    )
    shift = frame_shift_px(frame, shifted)
    assert shift == pytest.approx(8.0, abs=2.0)


# ---------------------------------------------------------------- as_array


def test_as_array_returns_data_for_frame() -> None:
    """Frame -> 其 .data 数组。"""
    frame = _make_frame()
    array = as_array(frame)
    assert array is not None
    assert array.shape == frame.data.shape


def test_as_array_passes_through_ndarray() -> None:
    """裸数组原样返回。"""
    raw = np.zeros((10, 10, 3), dtype=np.uint8)
    assert as_array(raw) is raw


def test_as_array_rejects_none() -> None:
    """None 返回 None，不抛异常。"""
    assert as_array(None) is None


def test_as_array_rejects_empty_array() -> None:
    """空数组视为无效帧（cv2 对空图也会报错）。"""
    assert as_array(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_as_array_rejects_random_object() -> None:
    """没有 .data 的普通对象返回 None。"""

    class Weird:
        pass

    assert as_array(Weird()) is None


def test_as_array_handles_object_with_non_array_data() -> None:
    """有 .data 但 .data 不是数组时返回 None。"""

    class Weird:
        data = "not an array"

    assert as_array(Weird()) is None


# ---------------------------------------------------------------- 失败不崩


def test_save_frame_does_not_raise_on_none(tmp_path) -> None:
    """**核心保证**：传 None 不抛异常，只返回 False。

    存图是诊断辅助，不能因为一次空帧就崩掉整场真机测试。
    """
    assert save_frame(None, tmp_path / "x.png") is False


def test_save_frame_does_not_raise_on_garbage(tmp_path) -> None:
    """传垃圾对象也不抛异常。"""
    assert save_frame(object(), tmp_path / "x.png") is False
    assert save_frame("a string", tmp_path / "x.png") is False


def test_save_frame_rejects_bad_suffix(tmp_path) -> None:
    """不支持的扩展名返回 False，不抛异常。"""
    frame = _make_frame()
    assert save_frame(frame, tmp_path / "x.xyz") is False


def test_save_frame_creates_parent_directory(tmp_path) -> None:
    """父目录不存在时自动创建。"""
    frame = _make_frame()
    target = tmp_path / "nested" / "deep" / "shot.png"
    assert save_frame(frame, target) is True
    assert target.exists()


def test_save_frame_accepts_str_path(tmp_path) -> None:
    """接受字符串路径（调用方常直接拼字符串）。"""
    frame = _make_frame()
    target = tmp_path / "shot.png"
    assert save_frame(frame, str(target)) is True


# ---------------------------------------------------------------- 诊断信息


def test_describe_frame_gives_shape_and_dtype() -> None:
    """描述要能直接看出"这是什么、多大"。"""
    text = describe_frame(_make_frame(64, 80))
    assert "Frame" in text
    assert "64" in text and "80" in text
    assert "uint8" in text


def test_describe_frame_handles_none() -> None:
    """None 的描述不能抛异常。"""
    assert "NoneType" in describe_frame(None)


# ---------------------------------------------------------------- 边界输入


def test_frame_shift_px_returns_nan_for_mismatched_shapes() -> None:
    """尺寸不一致返回 nan，不猜位移。"""
    a = _make_frame(120, 160)
    b = _make_frame(100, 160)
    assert np.isnan(frame_shift_px(a, b))


def test_frame_shift_px_returns_nan_for_none() -> None:
    """任一帧无效时返回 nan。"""
    frame = _make_frame()
    assert np.isnan(frame_shift_px(None, frame))
    assert np.isnan(frame_shift_px(frame, None))


def test_frame_shift_px_handles_grayscale_input() -> None:
    """灰度数组也要能处理（不同 Provider 可能给单通道）。"""
    rng = np.random.default_rng(3)
    gray = rng.integers(0, 256, size=(120, 160), dtype=np.uint8)
    assert not np.isnan(frame_shift_px(gray, gray))

# ---------------------------------------------------------------- 环境坑记录


def test_save_frame_works_even_though_imwrite_is_broken(tmp_path) -> None:
    """**环境坑记录**：本机 cv2.imwrite 失效，但 save_frame 仍必须能存图。

    实测（2026-11-28，OpenCV 5.0.0）：`cv2.imwrite` 对任何路径都返回 False
    且不写文件，而同样图像的 `cv2.imencode` 正常。

    因此 save_frame 走"imencode + Python 文件 IO"而不是 imwrite。
    这条测试的作用：若有人日后"简化"回 imwrite，会在这里失败。
    """
    cv2 = pytest.importorskip("cv2")
    frame = _make_frame()
    target = tmp_path / "evidence.png"

    # 先确认环境确实有这个坑（否则本条测试的前提不成立，跳过即可）。
    probe_path = tmp_path / "probe.png"
    imwrite_works = bool(cv2.imwrite(str(probe_path), frame.data))
    if imwrite_works:
        pytest.skip("本机 cv2.imwrite 正常，无需绕行（该环境坑不存在）")

    assert save_frame(frame, target) is True, (
        "imwrite 失效时必须走 imencode 兜底，否则真机证据全部丢失"
    )
    assert target.exists()
    assert target.stat().st_size > 0


def test_saved_png_is_readable(tmp_path) -> None:
    """存出来的 PNG 必须是**可读的真图片**，不是空文件。"""
    cv2 = pytest.importorskip("cv2")
    frame = _make_frame(64, 80)
    target = tmp_path / "readable.png"
    assert save_frame(frame, target) is True

    decoded = cv2.imdecode(np.frombuffer(target.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None, "存出的 PNG 无法被解码，说明文件损坏"
    assert decoded.shape[:2] == (64, 80), "存出的图片尺寸与原帧不一致"
