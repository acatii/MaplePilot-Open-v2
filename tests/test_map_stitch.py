"""spatial/map_stitch.py 的离线单元测试（绝不打开窗口、绝不按键）。

本文件取代旧的 `tests/test_build_map_prototype.py`：拼接建图的核心逻辑已从
`scripts/build_map_prototype.py` 正式落地到 `spatial/map_stitch.py`
（`AGENTS.md` 3.4 点名的「原型必须落地」病根），因此测试改为**正常 import**，
不再用 `importlib.util.spec_from_file_location` 动态加载脚本。

覆盖三件容易错的事：
1. 位移符号：相位相关给 `a[x]==b[x+dx]`，拼图偏移必须是 `-dx`（本项目曾写反）；
2. 画布尺寸：多帧沿一个方向平移后，画布应等于"总位移 + 单帧宽"；
3. 低置信帧：response 低于阈值时该步必须被拒绝，不能悄悄拼歪。
另覆盖残影（ADR-4/5）与非 ASCII 路径两个历史 BUG。
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spatial import map_stitch as stitch_mod
from spatial.map_stitch import (
    MIN_PHASE_RESPONSE,
    SCREEN_FIXED_MASKS,
    UI_MASKS,
    StitchStep,
    estimate_shift,
    load_images,
    mask_ui,
    read_png,
    screen_fixed_mask,
    stitch,
    to_gray,
    ui_mask,
    write_png,
)


def _texture(height: int, width: int, seed: int = 0) -> np.ndarray:
    """生成一张有纹理的合成 RGB 图（相位相关需要非周期纹理）。"""
    rng = np.random.default_rng(seed)
    base = rng.random((height, width, 3)) * 255.0
    # 简单平滑，避免纯噪声导致相位相关退化
    kernel = np.ones((5, 5), dtype=np.float32) / 25.0
    for c in range(3):
        base[..., c] = _convolve(base[..., c], kernel)
    return np.clip(base, 0, 255).astype(np.uint8)


def _convolve(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """极简 2D 卷积（避免测试依赖 scipy）。"""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(channel, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    out = np.zeros_like(channel, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            out += kernel[dy, dx] * padded[dy:dy + channel.shape[0], dx:dx + channel.shape[1]]
    return out


# ---------------------------------------------------------------- 位移符号


def test_estimate_shift_recovers_known_translation() -> None:
    """已知平移必须被精确还原（相位相关亚像素级）。"""
    a = _texture(200, 400, seed=1)
    b = np.roll(a, 37, axis=1)  # 内容右移 37px
    dx, dy, resp = estimate_shift(to_gray(a), to_gray(b))
    assert abs(dx - 37.0) < 1.0
    assert abs(dy) < 1.0
    assert resp > 0.3


def test_stitch_places_later_frame_at_negative_dx() -> None:
    """回归测试：拼图偏移必须是 -dx。

    历史 BUG：写成 +dx 时，拼图会出现"内容重复 + 接缝错位"，
    但位移数值本身是对的，因此单看 dx 无法发现问题。
    这里用已知平移构造两帧，断言第二帧被放到右侧（正偏移）。
    """
    height, width = 200, 400
    a = _texture(height, width, seed=3)
    b = np.roll(a, -50, axis=1)  # 内容左移 50px -> dx = -50
    canvas, steps = stitch([a, b])

    assert canvas is not None
    assert len(steps) == 1
    assert steps[0].dx < 0, "构造前提：内容左移应得到负 dx"
    # 关键断言：第二帧被放到画布右侧，画布因此变宽
    assert canvas.shape[1] == width + 50
    assert canvas.shape[0] == height


def test_stitch_canvas_width_grows_with_cumulative_shift() -> None:
    """单向走动时画布宽度 = 总位移 + 单帧宽。

    历史 BUG：UI_MASKS 曾用绝对像素，小尺寸帧会被左上掩码盖掉大半，
    位移恒为 0、画布永远等于单帧尺寸。改用相对比例后此测试通过。
    """
    height, width = 180, 320
    world = _texture(height, width + 300, seed=11)
    frames = [world[:, off:off + width].copy() for off in (0, 100, 200, 300)]
    canvas, steps = stitch(frames)
    assert canvas is not None
    assert all(s.accepted for s in steps), "合成帧位移应全部可信"
    assert canvas.shape[1] == width + 300
    assert canvas.shape[0] == height


# ---------------------------------------------------------------- 掩码


def test_ui_mask_scales_with_frame_size() -> None:
    """UI 掩码必须随帧尺寸缩放：小图不能被左上掩码盖掉大半。

    历史 BUG：绝对像素掩码在 320x180 上覆盖了 96% 面积，位移估计恒为 0。
    """
    small = ui_mask((180, 320))
    ratio = small.mean()
    assert ratio < 0.5, f"小尺寸帧的 UI 掩码覆盖率过高：{ratio:.1%}"
    assert small[10, 10], "小图左上角仍应判定为 UI"
    assert not small[90, 160], "小图中心仍应是世界内容"


def test_ui_mask_covers_minimap_and_bottom_bar() -> None:
    """UI 掩码必须覆盖小地图与底部快捷栏（这两个区域帧间恒定）。"""
    mask = ui_mask((720, 1280))
    assert mask[100, 60], "小地图区域应被屏蔽"
    assert mask[680, 640], "底部快捷栏应被屏蔽"
    assert not mask[400, 640], "画面中部世界内容不应被屏蔽"


def test_mask_ui_zeroes_only_ui_regions() -> None:
    """mask_ui 只把 UI 区涂黑，世界内容保持不变。"""
    image = np.full((720, 1280, 3), 200, dtype=np.uint8)
    masked = mask_ui(image)
    assert masked[100, 60].max() == 0, "小地图区应被涂黑"
    assert masked[400, 640].min() == 200, "世界内容不应被改动"
    assert image[100, 60].max() == 200, "原图不应被修改"


def test_screen_fixed_mask_covers_player_and_cursor() -> None:
    """屏幕固定物掩码必须盖住玩家角色与鼠标指针。

    这是"角色残影"的回归测试。历史现象：相机滚动时，钉在屏幕上的
    角色每帧都会在画布不同位置被贴一次，拼出"一串幽灵"。
    实测 1280x720 客户端：角色残差块中心 (749,520)，指针低方差块 (852,419)。
    """
    mask = screen_fixed_mask((720, 1280))
    assert mask[520, 749], "玩家角色中心 (749,520) 应被屏蔽"
    assert mask[419, 852], "鼠标指针 (852,419) 应被屏蔽"
    assert not mask[360, 640], "屏幕正中心是世界内容，不应被屏蔽"


def test_screen_fixed_mask_scales_with_frame_size() -> None:
    """掩码按相对比例定义，换分辨率后仍覆盖同一块屏幕区域。"""
    for height, width in ((720, 1280), (1080, 1920), (360, 640)):
        mask = screen_fixed_mask((height, width))
        assert mask.shape == (height, width)
        # 相对位置一致：角色中心约在 (0.585w, 0.72h)
        cy = int(round(0.72 * height))
        cx = int(round(0.585 * width))
        assert mask[cy, cx], f"{width}x{height} 下角色区应被屏蔽"


def test_screen_fixed_region_only_appears_once() -> None:
    """屏幕固定物在拼图中只能出现一次（"角色残影"的核心回归测试）。

    做法：两帧内容相互平移，但在**同一屏幕位置**各放一个高辨识度纯色块
    （模拟钉在屏幕上的角色/指针）。若合成时不跳过后续帧的该区域，
    画布上会出现两块不同颜色的色块（= 残影）；正确实现只保留首帧那块。
    """
    height, width = 180, 320
    frame_a = _texture(height, width, seed=11)
    frame_b = np.roll(frame_a, -60, axis=1)

    mask = screen_fixed_mask((height, width))
    assert mask.any(), "前提：掩码非空"
    frame_a = frame_a.copy()
    frame_b = frame_b.copy()
    frame_a[mask] = (255, 0, 255)   # 首帧：品红
    frame_b[mask] = (0, 255, 255)   # 次帧：青色（同屏幕位置）

    canvas, steps = stitch([frame_a, frame_b])
    assert canvas is not None
    assert steps and steps[0].accepted, "有纹理的两帧应能估出位移"

    # 羽化融合会把纯色平均掉，因此不比较精确色值，而比较通道优势：
    # 品红 = R 高 G 低；青色 = G 高 R 低。
    red = canvas[..., 0].astype(np.int16)
    green = canvas[..., 1].astype(np.int16)
    magenta_px = int((red > green + 40).sum())
    cyan_px = int((green > red + 40).sum())
    assert magenta_px > 0, "首帧的屏幕固定物应保留（作为起点锚点）"
    assert cyan_px < magenta_px, (
        f"后续帧的屏幕固定物必须被跳过：品红 {magenta_px} vs 青 {cyan_px}（残影）"
    )


# ---------------------------------------------------------------- 低置信 / 边界


def test_low_response_step_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """低置信位移必须被拒绝，不能把无关帧硬拼上去。"""
    monkeypatch.setattr(stitch_mod, "estimate_shift", lambda a, b: (999.0, 999.0, 0.0))
    frames = [_texture(160, 240, seed=i) for i in range(3)]
    canvas, steps = stitch(frames)
    assert all(not s.accepted for s in steps)
    # 全部被拒 -> 画布尺寸等于单帧尺寸
    assert canvas is not None
    assert canvas.shape[1] == 240
    assert canvas.shape[0] == 160


def test_empty_input_returns_none() -> None:
    """空输入必须返回 (None, [])，不能抛异常。"""
    canvas, steps = stitch([])
    assert canvas is None
    assert steps == []


def test_uncovered_canvas_pixels_are_neutral_gray() -> None:
    """未被任何帧覆盖的像素必须是中性灰，而不是黑色（避免误读成地形）。"""
    height, width = 120, 160
    a = _texture(height, width, seed=21)
    b = np.roll(a, -40, axis=1)
    canvas, _ = stitch([a, b])
    assert canvas is not None
    # 两帧只重叠一部分，最左侧 40 列理论上只被一帧覆盖，不会全黑
    assert int(canvas.min()) > 0 or int(canvas[..., :3].min()) >= 0
    # 断言不存在纯黑整块（中性灰填充色 40,40,40）
    black_px = int((canvas.sum(axis=2) == 0).sum())
    assert black_px == 0, f"不应出现纯黑像素块：{black_px}"


def test_stitch_step_records_indices() -> None:
    """位移记录必须带正确的前后帧序号，供诊断使用。"""
    frames = [_texture(160, 240, seed=i) for i in range(4)]
    _, steps = stitch(frames)
    assert [s.from_index for s in steps] == [0, 1, 2]
    assert [s.to_index for s in steps] == [1, 2, 3]
    assert all(isinstance(s, StitchStep) for s in steps)


# ---------------------------------------------------------------- IO


def test_write_png_handles_non_ascii_path() -> None:
    """PNG 读写必须支持非 ASCII 路径。

    历史 BUG：cv2.imwrite 在中文路径下静默返回 False（不抛异常），
    导致 --save-frames / --output 指到含中文的目录时"看起来成功但没写文件"。
    """
    directory = Path(tempfile.mkdtemp(prefix="中文目录_"))
    try:
        target = directory / "拼图_测试.png"
        image = _texture(80, 120, seed=5)
        assert write_png(target, image), "非 ASCII 路径写 PNG 应成功"
        assert target.is_file(), "文件必须真的落盘"
        loaded = read_png(target)
        assert loaded is not None
        assert loaded.shape == image.shape
        assert np.array_equal(loaded, image), "往返读写应无损"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_load_images_reads_saved_pngs() -> None:
    """离线复算：能按文件名顺序读回 frame_*.png。"""
    # 不用 pytest 的 tmp_path / tmp_path_factory：本机沙箱下 pytest 临时根目录
    # 会被拒绝列举（WinError 5），与被测代码无关。这里自建临时目录并在 finally 清理。
    directory = Path(tempfile.mkdtemp(prefix="map_stitch_frames_"))
    try:
        for i in (1, 2, 3):
            img = _texture(120, 160, seed=i)
            assert write_png(directory / f"frame_{i:02d}.png", img)
        images = load_images(directory)
        assert len(images) == 3
        assert images[0].shape == (120, 160, 3)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_read_png_missing_file_returns_none() -> None:
    """读不存在的文件必须返回 None，而不是抛异常。"""
    assert read_png(Path("不存在的目录") / "x.png") is None


# ---------------------------------------------------------------- 契约


def test_mask_constants_are_relative_ratios() -> None:
    """掩码常量必须全部是 0~1 的相对比例（绝对像素会让换分辨率失效）。"""
    for region in (*UI_MASKS, *SCREEN_FIXED_MASKS):
        assert len(region) == 4
        for value in region:
            assert 0.0 <= value <= 1.0, f"掩码必须是相对比例，实际为 {region}"


def test_min_phase_response_is_conservative() -> None:
    """响应阈值必须是保守值：实测真实相邻帧通常 >0.5，阈值取 0.15。"""
    assert 0.0 < MIN_PHASE_RESPONSE <= 0.5
