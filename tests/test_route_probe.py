"""scripts/run_route_probe.py 的离线单元测试。

这些测试**绝不触发真实输入、绝不打开真实窗口**：
- 完整性读取、前台窗口查询、窗口绑定全部 monkeypatch 替换；
- 截图 Provider 替换为合成帧，输入后端替换为内存假后端。

覆盖验收点：
- 前置判定：非 High 拒绝、目标完整性更高拒绝、满足时放行；
- 退出码常量与安全上限默认值；
- 角色模板缺失 / 无法解码 -> 退出码 5，且不按键；
- --goal 解析（含中文逗号、非整数、非法坐标）；
- 区域比例换算在 1280x720 上等于实测像素区域；
- PNG 写入是合法 PNG（魔数 + IHDR 尺寸）；
- --dry-run 只定位与规划、绝不按键；
- 真实循环路径：到达 -> 退出码 0；未到达 -> 退出码 4；两者都 stop 后端。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from capture.provider import CaptureProvider, DpiInfo, Frame, Roi, WindowInfo
from input.backend import InputBackend, ScreenBounds
from input.key_state import KeyStateManager
from safety.validator import SafetyValidator
from spatial.coordinate import Coordinate
from spatial.route import Route, RoutePath, RouteStep

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_route_probe.py"

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
TEMPLATE_SIZE = 10
WORLD_STEP = 3


def _load_probe():
    """按文件路径加载探针脚本模块（scripts/ 不是包，无法常规 import）。"""
    assert SCRIPT.is_file(), f"探针脚本不存在：{SCRIPT}"
    spec = importlib.util.spec_from_file_location("run_route_probe", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    """加载一次的探针模块。"""
    return _load_probe()


class _World:
    """模拟世界：角色位置随按键移动。"""

    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y
        self.moves: list[tuple[str, int, int]] = []

    def advance(self, key: str) -> None:
        if key == "right":
            self.x += WORLD_STEP
        elif key == "left":
            self.x -= WORLD_STEP
        elif key == "down":
            self.y += WORLD_STEP
        elif key == "up":
            self.y -= WORLD_STEP
        else:
            raise AssertionError(f"世界收到了非方向键：{key!r}")
        self.moves.append((key, self.x, self.y))


def _template_image() -> np.ndarray:
    """构造高方差角色图案（三通道 uint8）。"""
    ys, xs = np.mgrid[0:TEMPLATE_SIZE, 0:TEMPLATE_SIZE]
    value = ((xs * 41 + ys * 67 + xs * ys * 13) % 256).astype(np.uint8)
    return np.stack([value, value, value], axis=2)


class _WorldProvider(CaptureProvider):
    """把角色图案画在模拟世界坐标处的截图 Provider。"""

    name = "mock"

    def __init__(self, world: _World) -> None:
        self._world = world
        self.hwnd: int | None = 12345
        self.grabbed = 0

    def grab(self, roi: Roi | None = None) -> Frame:
        data = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 128, dtype=np.uint8)
        patch = _template_image()
        left = int(self._world.x) - TEMPLATE_SIZE // 2
        top = int(self._world.y) - TEMPLATE_SIZE // 2
        data[top : top + TEMPLATE_SIZE, left : left + TEMPLATE_SIZE] = patch
        self.grabbed += 1
        return Frame(data=data, source=self.name, captured_at=0.0)

    def window_info(self) -> WindowInfo:
        return WindowInfo(
            title="YOUR_CLIENT_TITLE-V1.33 (1.33.25) [33ms]",
            hwnd=self.hwnd,
            left=0,
            top=0,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            visible=True,
            source=self.name,
        )

    def dpi(self) -> DpiInfo:
        return DpiInfo(scale=1.0, dpi=96, aware=True, source=self.name)

    def __enter__(self) -> _WorldProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


class _FakeBackend(InputBackend):
    """内存假后端：只记录调用，绝不接触真实键鼠。"""

    def __init__(self, bounds: ScreenBounds, world: _World | None = None) -> None:
        super().__init__(bounds)
        self.calls: list[tuple[str, object]] = []
        self.world = world

    def press(self, key: str) -> None:
        self._assert_running()
        self.calls.append(("press", self._check_key(key)))

    def release(self, key: str) -> None:
        self._assert_running()
        normalized = self._check_key(key)
        self.calls.append(("release", normalized))
        if self.world is not None:
            self.world.advance(normalized)

    def move(self, x: int, y: int) -> None:
        self._assert_running()
        self.calls.append(("move", (x, y)))

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._assert_running()
        self.calls.append(("click", (x, y, button)))

    def stop(self) -> None:
        self._mark_stopped()
        self.calls.append(("stop", None))

    @property
    def presses(self) -> list[str]:
        return [str(value) for kind, value in self.calls if kind == "press"]


def _platform_route(y: int = 100, start: int = 95, end: int = 125) -> Route:
    """一条水平平台路线。"""
    steps = tuple(
        RouteStep(position=Coordinate.map_point(x, y), action="platform")
        for x in range(start, end + 1)
    )
    return Route(
        map_name="route-probe-test",
        source="<test>",
        paths=(RoutePath(path_type="platform", steps=steps),),
    )


def _write_template(probe, path: Path) -> Path:
    """用探针自己的 PNG 写入器生成模板文件。"""
    probe.write_png(path, np.ascontiguousarray(_template_image()))
    return path


# ----------------------------------------------------------- 常量


def test_exit_codes_and_limits(probe) -> None:
    """退出码与安全上限默认值必须符合约定。"""
    assert probe.EXIT_ARRIVED == 0
    assert probe.EXIT_PRECONDITION == 2
    assert probe.EXIT_NO_WINDOW == 3
    assert probe.EXIT_NOT_ARRIVED == 4
    assert probe.EXIT_TEMPLATE_MISSING == 5
    assert probe.DEFAULT_MAX_ITERATIONS == 5
    assert probe.DEFAULT_MAX_HOLD_SECONDS == 0.2


def test_region_matches_measured_pixels(probe) -> None:
    """比例换算在 1280x720 上等于 standalone 探针的实测像素区域。"""
    top, bottom, left, right = probe._region(1280, 720)
    assert (top, bottom, left, right) == (395, 500, 310, 400)


def test_png_writer_emits_valid_png(probe) -> None:
    """PNG 魔数与 IHDR 尺寸必须正确（用标准库解析验证）。"""
    import struct

    path = ROOT / ".tmp" / "route_probe_test" / "probe_png.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.ascontiguousarray(_template_image())
    probe.write_png(path, array)
    data = path.read_bytes()
    assert data[:8] == bytes([137, 80, 78, 71, 13, 10, 26, 10])
    assert data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (TEMPLATE_SIZE, TEMPLATE_SIZE)


# ----------------------------------------------------------- 前置判定


def test_precondition_rejects_non_admin(probe, monkeypatch) -> None:
    """非 High 完整性必须拒绝，且消息里说明未按键。"""
    monkeypatch.setattr(probe, "read_integrity", lambda pid=0: ("S-1-16-4096", "Low"))
    with pytest.raises(probe.ProbeError) as info:
        probe.check_precondition(1234)
    assert info.value.exit_code == probe.EXIT_PRECONDITION
    assert "未按任何键" in str(info.value)


def test_precondition_rejects_higher_target(probe, monkeypatch) -> None:
    """目标窗口完整性更高时必须拒绝。"""
    levels = {0: ("S-1-16-12288", "High"), 4321: ("S-1-16-16384", "System")}

    def fake(pid=0):
        return levels[pid]

    monkeypatch.setattr(probe, "read_integrity", fake)
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 4321)
    with pytest.raises(probe.ProbeError) as info:
        probe.check_precondition(1234)
    assert info.value.exit_code == probe.EXIT_PRECONDITION


def test_precondition_accepts_admin(probe, monkeypatch) -> None:
    """管理员 + 目标 High 时必须放行，并回填两侧完整性事实。"""
    monkeypatch.setattr(probe, "read_integrity", lambda pid=0: ("S-1-16-12288", "High"))
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 4321)
    facts = probe.check_precondition(1234)
    assert facts["agent_integrity"] == "High"
    assert facts["game_integrity"] == "High"


def test_integrity_label_mapping(probe) -> None:
    """完整性 SID -> 级别名映射必须覆盖实测值。"""
    assert probe.INTEGRITY_LABELS["S-1-16-4096"] == "Low"
    assert probe.INTEGRITY_LABELS["S-1-16-12288"] == "High"
    assert probe.INJECTABLE_LEVELS == frozenset({"High", "System", "Protected"})
    assert probe.INTEGRITY_RANK["High"] < probe.INTEGRITY_RANK["System"]


# ----------------------------------------------------------- goal 解析


def test_parse_goal_valid(probe) -> None:
    """合法 goal 解析为 map 坐标。"""
    point = probe._parse_goal("118,60")
    assert point == Coordinate.map_point(118, 60)
    assert point.is_map


def test_parse_goal_accepts_chinese_comma(probe) -> None:
    """中文逗号也要接受（用户手输常见）。"""
    assert probe._parse_goal("118，60") == Coordinate.map_point(118, 60)


def test_parse_goal_rejects_malformed(probe) -> None:
    """格式或数值非法必须明确报错。"""
    for text in ("118", "118,60,1", "a,b"):
        with pytest.raises(probe.ProbeError) as info:
            probe._parse_goal(text)
        assert info.value.exit_code == probe.EXIT_PRECONDITION


# ----------------------------------------------------------- 模板


def test_missing_template_exit_code(probe) -> None:
    """模板缺失必须给出退出码 5 并提示先采集模板。"""
    missing = ROOT / ".tmp" / "route_probe_test" / "no_such_template.png"
    with pytest.raises(probe.ProbeError) as info:
        probe.load_character_template(missing)
    assert info.value.exit_code == probe.EXIT_TEMPLATE_MISSING
    assert "--capture-template" in str(info.value)


def test_template_roundtrip(probe) -> None:
    """PNG 写入后能被 Template.from_file 读回。"""
    path = _write_template(probe, ROOT / ".tmp" / "route_probe_test" / "character.png")
    template = probe.load_character_template(path)
    assert template.size == (TEMPLATE_SIZE, TEMPLATE_SIZE)


def test_corrupt_template_exit_code(probe) -> None:
    """损坏的模板文件必须报退出码 5，不能静默当成可用模板。"""
    bad = ROOT / ".tmp" / "route_probe_test" / "bad.png"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"not a png at all")
    with pytest.raises(probe.ProbeError) as info:
        probe.load_character_template(bad)
    assert info.value.exit_code == probe.EXIT_TEMPLATE_MISSING


# ----------------------------------------------------------- 执行路径


def _args(probe, **overrides):
    """构造默认命令行参数（不含 --capture-template）。"""
    base = probe._parse_args([])
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def _install_fakes(probe, monkeypatch, world: _World, *, admin: bool = True):
    """把窗口/完整性/后端全部替换为离线假件。"""
    provider = _WorldProvider(world)
    monkeypatch.setattr(probe, "_open_provider", lambda: provider)
    monkeypatch.setattr(probe, "focus_window", lambda hwnd: True)
    if admin:
        monkeypatch.setattr(probe, "read_integrity", lambda pid=0: ("S-1-16-12288", "High"))
    else:
        monkeypatch.setattr(probe, "read_integrity", lambda pid=0: ("S-1-16-4096", "Low"))
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 4321)

    backends: list[_FakeBackend] = []
    real = probe.wire_runtime

    def factory(*args, **kwargs):
        """替身 wire_runtime：返回带假后端的装配，其余字段与真实装配同形。"""
        backend = _FakeBackend(ScreenBounds(width=FRAME_WIDTH, height=FRAME_HEIGHT), world)
        backends.append(backend)
        validator = SafetyValidator(bounds=backend.bounds)
        validator.bind_backend(backend)
        return SimpleNamespace(
            backend=backend,
            validator=validator,
            key_state=KeyStateManager(backend),
            watchdog=None,
            config_source="test",
        )

    # 脚本已改为走 loop.wiring.wire_runtime()（AGENTS.md 3.4），
    # 因此假件注入点也从 SoftwareInputBackend 移到 wire_runtime。
    monkeypatch.setattr(probe, "wire_runtime", factory)
    return provider, backends, real


def test_dry_run_never_presses(probe, monkeypatch) -> None:
    """--dry-run 只定位与规划，绝不按键。"""
    world = _World(100, 100)
    provider, backends, _ = _install_fakes(probe, monkeypatch, world)
    map_path = ROOT / ".tmp" / "route_probe_test" / "map.json"
    template_path = _write_template(
        probe, ROOT / ".tmp" / "route_probe_test" / "character.png"
    )
    report: dict[str, object] = {}
    code = probe._run_loop(
        _args(probe, template=str(template_path), map=str(_write_map(probe, map_path)),
              goal="112,100", dry_run=True, out=str(ROOT / ".tmp" / "route_probe_test")),
        report,
        ROOT / ".tmp" / "route_probe_test",
    )
    assert code == probe.EXIT_ARRIVED
    assert report["located_map"] == "(100, 100)@map"
    assert report["located_confidence"] >= 0.8
    assert report["located_source"] == "template"
    assert report["plan_nodes"] > 0
    assert backends == [], "--dry-run 不得创建输入后端"
    assert provider.grabbed == 1


def test_loop_reaches_goal(probe, monkeypatch) -> None:
    """真实循环路径：到达目标 -> 退出码 0，且后端被 stop。"""
    world = _World(100, 100)
    _, backends, _ = _install_fakes(probe, monkeypatch, world)
    map_path = _write_map(probe, ROOT / ".tmp" / "route_probe_test" / "map.json")
    template_path = _write_template(
        probe, ROOT / ".tmp" / "route_probe_test" / "character.png"
    )
    report: dict[str, object] = {}
    code = probe._run_loop(
        _args(probe, template=str(template_path), map=str(map_path), goal="112,100"),
        report,
        ROOT / ".tmp" / "route_probe_test",
    )
    assert code == probe.EXIT_ARRIVED
    assert report["arrived"] is True
    assert report["backend_stopped"] is True
    assert report["iterations"] == 4
    assert len(report["trace"]) == 4
    assert backends and backends[0].presses == ["right"] * 4
    assert backends[0].stopped


def test_loop_reports_not_arrived(probe, monkeypatch) -> None:
    """目标太远 -> 退出码 4，且如实报 stop_reason。"""
    world = _World(100, 100)
    _, backends, _ = _install_fakes(probe, monkeypatch, world)
    map_path = _write_map(probe, ROOT / ".tmp" / "route_probe_test" / "map.json")
    template_path = _write_template(
        probe, ROOT / ".tmp" / "route_probe_test" / "character.png"
    )
    report: dict[str, object] = {}
    code = probe._run_loop(
        _args(probe, template=str(template_path), map=str(map_path), goal="125,100"),
        report,
        ROOT / ".tmp" / "route_probe_test",
    )
    assert code == probe.EXIT_NOT_ARRIVED
    assert report["arrived"] is False
    assert report["stop_reason"] == "已达最大循环次数"
    assert report["iterations"] == 5
    assert backends[0].stopped


def test_non_admin_aborts_before_input(probe, monkeypatch) -> None:
    """非管理员：前置判定失败，零按键。"""
    world = _World(100, 100)
    _, backends, _ = _install_fakes(probe, monkeypatch, world, admin=False)
    map_path = _write_map(probe, ROOT / ".tmp" / "route_probe_test" / "map.json")
    template_path = _write_template(
        probe, ROOT / ".tmp" / "route_probe_test" / "character.png"
    )
    report: dict[str, object] = {}
    with pytest.raises(probe.ProbeError) as info:
        probe._run_loop(
            _args(probe, template=str(template_path), map=str(map_path), goal="112,100"),
            report,
            ROOT / ".tmp" / "route_probe_test",
        )
    assert info.value.exit_code == probe.EXIT_PRECONDITION
    assert backends == [], "前置判定失败时不得创建输入后端"


def test_missing_map_aborts(probe, monkeypatch) -> None:
    """地图文件不存在 -> 前置失败退出码 2。"""
    _install_fakes(probe, monkeypatch, _World(100, 100))
    report: dict[str, object] = {}
    with pytest.raises(probe.ProbeError) as info:
        probe._run_loop(
            _args(probe, map=str(ROOT / ".tmp" / "route_probe_test" / "nope.json")),
            report,
            ROOT / ".tmp" / "route_probe_test",
        )
    assert info.value.exit_code == probe.EXIT_PRECONDITION


def test_main_capture_template_writes_pngs(probe, monkeypatch) -> None:
    """--capture-template 落盘角色模板与整帧 PNG，并返回 0。"""
    provider = _WorldProvider(_World(100, 100))
    monkeypatch.setattr(probe, "_open_provider", lambda: provider)
    out_dir = ROOT / ".tmp" / "route_probe_test" / "capture"
    code = probe.main(["--capture-template", "--out", str(out_dir)])
    assert code == 0
    assert (out_dir / "character.png").is_file()
    assert (out_dir / "full_frame.png").is_file()
    assert (out_dir / "character.png").read_bytes()[:8] == bytes(
        [137, 80, 78, 71, 13, 10, 26, 10]
    )


def test_main_abort_prints_json(probe, monkeypatch, capsys) -> None:
    """前置失败时 main 必须打印 JSON 报告并返回退出码。

    注意真实执行顺序：先加载地图与角色模板，再绑定窗口、做完整性判定。
    因此这里必须先提供模板，才能走到完整性判定这一步。
    """
    map_path = _write_map(probe, ROOT / ".tmp" / "route_probe_test" / "map.json")
    template_path = _write_template(
        probe, ROOT / ".tmp" / "route_probe_test" / "character.png"
    )
    monkeypatch.setattr(probe, "_open_provider", lambda: _WorldProvider(_World(100, 100)))
    monkeypatch.setattr(probe, "read_integrity", lambda pid=0: ("S-1-16-4096", "Low"))
    monkeypatch.setattr(probe, "_window_pid", lambda hwnd: 4321)
    code = probe.main(
        ["--goal", "118,60", "--map", str(map_path), "--template", str(template_path)]
    )
    assert code == probe.EXIT_PRECONDITION
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "aborted"
    assert "未按任何键" in payload["verdict"]


def _write_map(probe, path: Path) -> Path:
    """把测试路线写成 A 项目格式的 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    route = _platform_route()
    payload = [
        [
            {
                "path_type": path_obj.path_type,
                "points": [
                    {
                        "position": [step.x, step.y],
                        "action": step.action,
                        "connection": None,
                    }
                    for step in path_obj.steps
                ],
            }
            for path_obj in route.paths
        ]
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
