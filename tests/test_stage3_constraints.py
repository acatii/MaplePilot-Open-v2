"""阶段 3 硬约束静态自检（capture + perception），阶段 4 增补 spatial / decision / loop 约束。

逐条校验：
1. capture 不得引入第三方截图库（只允许 ctypes / numpy）；
2. perception 不得 import decision / loop / spatial（禁止在 perception 内做决策）；
3. 不得引入 YOLO（硬约束 6）；
4. perception 输出结构必须带 confidence 与 source；
5. 不引入 pyproject 未声明的第三方运行时依赖；
6. spatial 不得 import input / safety（spatial 只算坐标，不按键）；
7. decision 不得直接调用输入后端（决策只产出意图，由 loop 经 safety 执行）；
8. loop 必须经 SafetyValidator 才能输入（不得绕过安全护栏）。

修订说明（阶段 4 第二部分）：spatial / decision / loop 进入已实现集合；
knowledge / quality / webui / cli 仍必须保持纯骨架。
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", ".venv", ".venv2", ".tmp", ".trae", ".project", "build", "dist", "__pycache__"}

#: import 顶层模块名 → pyproject 依赖名 的别名映射。
#: opencv-python-headless 的导入名是 cv2，直接比对会把已声明依赖误判成未声明。
IMPORT_ALIASES = {"cv2": "opencv-python-headless"}

#: 尚未实现的包（必须保持纯骨架，不得越阶段实现）。
#: 阶段 4 第一部分实现 spatial，第二部分实现 decision / loop，故均不在此列。
#:
#: knowledge 于 2026-11-29 移出：参考数据源客户端解包成功后，该包有了第一个真实职责
#: ——存放**权威游戏数据**（物理常量 knowledge/physics.py、地图数据
#: knowledge/maps/）。这与"业务逻辑实现"不同，属于数据资产，符合该包
#: README 里写明的"怪物/地图数据"职责。见 docs/BEIDOU_ARCHITECTURE_PLAN.md。
FUTURE_PACKAGES = (
    "quality",
    "webui",
    "cli",
)

#: 阶段 3 允许出现的实现包。
STAGE3_PACKAGES = ("capture", "perception")

#: 阶段 4 已实现的包。
STAGE4_PACKAGES = ("spatial", "decision", "loop")


def _python_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*.py"):
        parts = set(path.relative_to(ROOT).parts[:-1])
        if parts & SKIP_DIRS or any(part.endswith(".egg-info") for part in parts):
            continue
        files.append(path)
    return sorted(files)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def test_capture_has_no_third_party_screenshot_library() -> None:
    """capture 只用 ctypes + numpy，禁止 mss / pyautogui / PIL.ImageGrab 等截图库。"""
    banned = {"mss", "pyautogui", "pyscreeze", "dxcam", "win32gui", "win32ui"}
    offenders = []
    for path in (ROOT / "capture").rglob("*.py"):
        hits = _imported_modules(path) & banned
        if hits:
            offenders.append(f"{path.name}: {sorted(hits)}")
    assert offenders == [], f"capture 引入第三方截图库：{offenders}"


def test_perception_does_not_import_decision_layers() -> None:
    """硬约束 5 / 禁止 3：perception 内不得做决策，不得依赖 spatial/decision/loop。"""
    banned = {"spatial", "decision", "loop", "input", "safety"}
    offenders = []
    for path in (ROOT / "perception").rglob("*.py"):
        hits = _imported_modules(path) & banned
        if hits:
            offenders.append(f"{path.name}: {sorted(hits)}")
    assert offenders == [], f"perception 依赖了决策/执行层：{offenders}"


#: V4 起允许保留的 YOLO **接口空壳**文件（只有数据结构 + 返回空列表）。
YOLO_INTERFACE_FILES: frozenset[str] = frozenset({"perception/yolo.py"})

#: 即便在空壳文件里，也严禁出现真实推理依赖。
YOLO_IMPLEMENTATION_TOKENS: tuple[str, ...] = (
    "ultralytics",
    "yolov5",
    "yolov8",
    "import yolo",
    "from yolo",
    "torch",
)


def test_no_yolo_anywhere() -> None:
    """硬约束 6：MVP 禁止**实现** YOLO；V4 起只允许空壳接口文件存在。

    原门禁一刀切禁止 "yolo" 字样，与 V4「预留 YOLO 接口空壳」的指令冲突。
    现在区分两件事：
    - 除 ``perception/yolo.py`` 外，任何 .py 出现 yolo/ultralytics/yolov5/yolov8 仍然失败；
    - 空壳文件本身也严禁真实推理依赖（ultralytics / torch / import yolo 等）。
    """
    offenders = []
    for path in _python_files():
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "tests":
            continue
        text = path.read_text(encoding="utf-8").lower()
        if relative.as_posix() in YOLO_INTERFACE_FILES:
            tokens = YOLO_IMPLEMENTATION_TOKENS
        else:
            tokens = ("yolo", "ultralytics", "yolov5", "yolov8")
        for token in tokens:
            if token in text:
                offenders.append(f"{relative}: {token}")
    assert offenders == [], f"出现 YOLO 实现引用：{offenders}"


def test_stage3_modules_exist() -> None:
    """阶段 3 产出物必须齐备。"""
    required = {
        "capture/provider.py",
        "capture/mock.py",
        "capture/windows.py",
        "perception/detector.py",
        "perception/fusion.py",
        # Agent任务指令.md 把 template.py 列为阶段 3 产出物；image_io.py 是它的解码依赖。
        "perception/template.py",
        "perception/image_io.py",
    }
    missing = [name for name in sorted(required) if not (ROOT / name).is_file()]
    assert missing == [], f"缺少阶段 3 产出物：{missing}"


def test_stage4_packages_stay_skeleton() -> None:
    """不越阶段：阶段 4+ 的包不得出现实现代码。"""
    offenders = []
    for package in FUTURE_PACKAGES:
        for path in (ROOT / package).rglob("*.py"):
            if path.name != "__init__.py":
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"越阶段实现：{offenders}"


def test_no_undeclared_third_party_runtime_imports() -> None:
    """不得引入 pyproject.toml 未声明的第三方运行时依赖。"""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = set()
    requirements = list(data["project"]["dependencies"])
    for extra in data["project"]["optional-dependencies"].values():
        requirements += list(extra)
    for requirement in requirements:
        declared.add(requirement.split(">")[0].split("<")[0].split("=")[0].split(";")[0].strip())

    stdlib = set(__import__("sys").stdlib_module_names)
    local_packages = {path.name for path in ROOT.iterdir() if (path / "__init__.py").is_file()}

    offenders: dict[str, set[str]] = {}
    for path in _python_files():
        for module in _imported_modules(path):
            if module in stdlib or module in local_packages:
                continue
            if IMPORT_ALIASES.get(module, module) in declared or module == "__future__":
                continue
            offenders.setdefault(str(path.relative_to(ROOT)), set()).add(module)
    assert offenders == {}, f"出现未声明依赖：{offenders}"




def test_spatial_does_not_import_input_or_safety() -> None:
    """spatial 只算坐标，不得依赖输入/执行层（否则会越过决策层直接按键）。"""
    banned = {"input", "safety", "decision", "loop", "capture", "perception"}
    offenders = []
    for path in (ROOT / "spatial").rglob("*.py"):
        hits = _imported_modules(path) & banned
        if hits:
            offenders.append(f"{path.name}: {sorted(hits)}")
    assert offenders == [], f"spatial 依赖了执行/决策层：{offenders}"


def test_spatial_hard_constraint_3_coordinates_carry_system() -> None:
    """硬约束 3 静态自检：spatial 不得构造无 system 的 Coordinate。

    校验方式：所有 Coordinate(...) 直接构造点都必须显式传 system，
    工厂方法 map_point / viewport_point 本身已写死 system。
    """
    offenders: list[str] = []
    for path in (ROOT / "spatial").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name != "Coordinate":
                continue
            keywords = {kw.arg for kw in node.keywords}
            if "system" not in keywords:
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"出现无 system 标识的 Coordinate 构造：{offenders}"


def test_spatial_has_no_eval() -> None:
    """禁止 eval / exec：外部 JSON 字符串只能走 ast.literal_eval。"""
    offenders: list[str] = []
    for path in (ROOT / "spatial").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec"}:
                    offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"spatial 内出现 eval/exec：{offenders}"


def test_stage4_modules_exist() -> None:
    """阶段 4 产出物（spatial + decision + loop）必须齐备。"""
    required = {
        "spatial/coordinate.py",
        "spatial/map_view.py",
        "spatial/route.py",
        "spatial/graph.py",
        "decision/strategy.py",
        "loop/runner.py",
    }
    missing = [name for name in sorted(required) if not (ROOT / name).is_file()]
    assert missing == [], f"缺少阶段 4 产出物：{missing}"


def test_decision_does_not_import_input_or_safety() -> None:
    """decision 只产出决策意图，不得直接调用输入后端或安全护栏。"""
    forbidden = {"input", "safety", "loop", "capture", "perception"}
    offenders = []
    for path in (ROOT / "decision").rglob("*.py"):
        used = _imported_modules(path) & forbidden
        if used:
            offenders.append((str(path.relative_to(ROOT)), sorted(used)))
    assert offenders == [], f"decision 不得依赖 {sorted(forbidden)}：{offenders}"


def test_loop_goes_through_safety_validator() -> None:
    """loop 必须经 SafetyValidator 才能输入（不得绕过安全护栏）。"""
    source = (ROOT / "loop" / "runner.py").read_text(encoding="utf-8")
    assert "SafetyValidator" in source, "loop/runner.py 必须挂载 SafetyValidator"
    assert "enforce(" in source, "loop/runner.py 必须用 validator.enforce 校验每次输入"
    assert "engage_kill_switch" in source or "kill_switch_engaged" in source, (
        "loop/runner.py 必须检查 kill switch 状态"
    )


def test_loop_hard_safety_limits() -> None:
    """阶段 4 第二部分的硬性安全上限必须写在代码里，且不能被调大。"""
    source = (ROOT / "loop" / "runner.py").read_text(encoding="utf-8")
    assert "MAX_ITERATIONS: Final[int] = 5" in source, "循环上限必须是 5 次"
    assert "MAX_KEY_HOLD_SECONDS: Final[float] = 0.2" in source, "单次按住上限必须是 0.2 秒"


def test_decision_and_loop_do_not_contain_combat_logic() -> None:
    """本轮任务明确排除打怪：decision / loop 不得含战斗相关标识。"""
    import re

    offenders = []
    for package in ("decision", "loop"):
        for path in (ROOT / package).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for word in ("attack", "combat", "monster", "damage", "death"):
                if re.search(rf"\b{word}\b", text, re.IGNORECASE):
                    offenders.append(f"{path.relative_to(ROOT)}:{word}")
    assert offenders == [], f"阶段 4 第二部分不应含打怪逻辑：{offenders}"

def test_pyproject_declares_stage3_dependencies() -> None:
    """onnxruntime 与 numpy 必须带版本约束声明。"""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    for name in ("onnxruntime", "numpy"):
        matched = [dep for dep in deps if dep.startswith(name)]
        assert matched, f"dependencies 缺少 {name}：{deps}"
        assert any((">=" in dep or "==" in dep or "<" in dep) for dep in matched), "必须带版本约束"
