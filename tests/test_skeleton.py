"""项目契约验收测试（阶段 1 建立，阶段 2 / 3 / 4 按新增实现修订）。

覆盖验收门：
- tree 输出与简报的 14 包一致，无多余包；
- 每个 README 存在且非空，且写明职责 / 输入 / 输出 / 禁止事项；
- 已声明的第三方运行时依赖只在允许的包内使用；
- .project/CURRENT_STATE.yaml 阶段、安全模式与能力就绪度与当前阶段一致。

修订说明（阶段 3）：capture / perception 进入已实现集合，骨架约束只作用于阶段 4+ 的包。
修订说明（阶段 4）：spatial 进入已实现集合（本阶段只做坐标模型 + 路线解析，
decision / loop 仍为骨架，不越阶段实现）。
"""

from __future__ import annotations

import ast
import importlib
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PACKAGES = (
    "core",
    "input",
    "capture",
    "perception",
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
)

#: 已实现（因此不再要求「只有骨架」）的包。
#: P0-1 起 core 有了第一个真实模块 core/config.py（配置体系），
#: 因此从 PENDING 移出；core 的其余职责（日志、状态机、kill switch）仍未实现，
#: 但骨架约束是按「包是否已有实现」分档，不是按「是否全部完成」分档。
IMPLEMENTED_PACKAGES = (
    "core",
    "input",
    "behavior",
    "safety",
    "capture",
    "perception",
    "spatial",
    "decision",
    "loop",
    # 2026-11-29：参考数据源客户端解包成功后，knowledge 有了第一个真实职责
    # ——存放权威游戏数据（物理常量、地图骨架、UI 素材）。
    # 这不是"业务逻辑实现"，而是数据资产，符合该包 README 写明的
    # "怪物/地图数据"职责。见 docs/BEIDOU_ARCHITECTURE_PLAN.md。
    "knowledge",
)

#: 仍必须是纯骨架的包（不得越阶段实现）。
PENDING_PACKAGES = tuple(
    name for name in EXPECTED_PACKAGES if name not in IMPLEMENTED_PACKAGES
)

README_SECTIONS = ("职责", "输入", "输出", "禁止事项")

#: import 顶层模块名 → pyproject 依赖名 的别名映射。
#: opencv-python-headless 的导入名是 cv2，直接比对会把已声明依赖误判成未声明。
IMPORT_ALIASES = {"cv2": "opencv-python-headless"}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _public_state_text() -> str:
    """读取公开仓库状态快照；内部治理快照不随公开仓库分发时显式跳过。"""
    path = ROOT / ".project" / "CURRENT_STATE.yaml"
    if not path.is_file():
        pytest.skip("公开仓库不包含内部治理快照 .project/CURRENT_STATE.yaml")
    return _read_text(path)


def _package_dirs() -> set[str]:
    """根目录下可导入的包目录（含 __init__.py，且不在隐藏目录中）。"""
    return {
        entry.name
        for entry in ROOT.iterdir()
        if entry.is_dir() and not entry.name.startswith(".") and (entry / "__init__.py").is_file()
    }


@pytest.mark.parametrize("name", EXPECTED_PACKAGES)
def test_package_layout(name: str) -> None:
    """每个包目录必须存在 __init__.py 与非空 README.md。"""
    package_dir = ROOT / name
    assert package_dir.is_dir(), f"缺少包目录：{name}"
    assert (package_dir / "__init__.py").is_file(), f"缺少 {name}/__init__.py"
    assert (package_dir / "README.md").is_file(), f"缺少 {name}/README.md"
    assert _read_text(package_dir / "README.md").strip(), f"{name}/README.md 为空"


@pytest.mark.parametrize("name", EXPECTED_PACKAGES)
def test_readme_sections(name: str) -> None:
    """README 必须写明职责 / 输入 / 输出 / 禁止事项。"""
    text = _read_text(ROOT / name / "README.md")
    for section in README_SECTIONS:
        assert section in text, f"{name}/README.md 缺少「{section}」章节"


def test_no_extra_packages() -> None:
    """tree 输出必须与简报的 14 包一致，无多余包。"""
    actual = _package_dirs()
    expected = set(EXPECTED_PACKAGES)
    assert actual == expected, f"多余或缺失的包目录：{actual ^ expected}"


@pytest.mark.parametrize("name", PENDING_PACKAGES)
def test_pending_packages_contain_only_skeleton(name: str) -> None:
    """尚未实现的包只允许 __init__.py 与 README.md（tests 包按定义需放测试模块）。"""
    if name == "tests":
        pytest.skip("tests 包按定义存放测试模块")
    files = sorted(p.name for p in (ROOT / name).iterdir() if p.is_file())
    assert files == ["README.md", "__init__.py"], f"{name} 含当前阶段之外的文件：{files}"


@pytest.mark.parametrize("name", PENDING_PACKAGES)
def test_pending_package_exposes_nothing(name: str) -> None:
    """尚未实现的包不得暴露任何公开接口。"""
    module = importlib.import_module(name)
    assert module.__all__ == [], f"{name} 在未实现阶段不应暴露公开接口"


@pytest.mark.parametrize("name", PENDING_PACKAGES)
def test_pending_package_has_no_logic(name: str) -> None:
    """尚未实现的包 __init__.py 只允许文档字符串，不得含 import 或业务代码。"""
    source = _read_text(ROOT / name / "__init__.py")
    tree = ast.parse(source)
    forbidden = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    offenders = [type(node).__name__ for node in ast.walk(tree) if isinstance(node, forbidden)]
    assert not offenders, f"{name}/__init__.py 在未实现阶段不得含实现代码：{offenders}"


@pytest.mark.parametrize("name", IMPLEMENTED_PACKAGES)
def test_implemented_packages_expose_interface(name: str) -> None:
    """已实现的包必须暴露公开接口。"""
    module = importlib.import_module(name)
    assert module.__all__, f"{name} 已实现，必须暴露公开接口"


def test_pyproject_contract() -> None:
    """pyproject.toml 必须声明 Python >= 3.11、含 ruff 与 pytest 配置。"""
    data = tomllib.loads(_read_text(ROOT / "pyproject.toml"))
    project = data["project"]
    assert project["requires-python"].startswith(">=3.11"), project["requires-python"]
    assert "dev" in project["optional-dependencies"]
    dev = " ".join(project["optional-dependencies"]["dev"])
    assert "ruff" in dev and "pytest" in dev, dev
    assert data["tool"]["ruff"]["target-version"] == "py311"
    assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]


def test_pyproject_declares_runtime_dependencies_with_constraint() -> None:
    """运行时依赖必须声明版本约束；pydirectinput 仅限 Windows。"""
    data = tomllib.loads(_read_text(ROOT / "pyproject.toml"))
    deps = data["project"]["dependencies"]
    for name in ("pydirectinput", "onnxruntime", "numpy"):
        matched = [dep for dep in deps if dep.startswith(name)]
        assert matched, f"dependencies 缺少 {name}：{deps}"
        assert any((">=" in dep or "==" in dep) for dep in matched), f"{name} 必须带版本约束"
    pdi = next(dep for dep in deps if dep.startswith("pydirectinput"))
    assert "sys_platform" in pdi, f"pydirectinput 仅限 Windows 平台：{pdi}"


def test_ci_covers_both_platforms() -> None:
    """CI 必须包含 Ubuntu（ruff + pytest）与 Windows（pytest + 冒烟）两个 job。"""
    text = _read_text(ROOT / ".github" / "workflows" / "ci.yml")
    assert "ubuntu-latest" in text
    assert "windows-latest" in text
    assert "ruff check" in text
    assert "windows_smoke" in text


def test_current_state_contract() -> None:
    """CURRENT_STATE.yaml：阶段 = 阶段 4、安全模式 = CONTROLLED_EXECUTION。"""
    text = _public_state_text()
    assert "stage: stage4_spatial_decision" in text
    assert "safety_mode: CONTROLLED_EXECUTION" in text

    capabilities: dict[str, str] = {}
    in_capabilities = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "capabilities:":
            in_capabilities = True
            continue
        if in_capabilities and raw and not raw[0].isspace():
            break
        if in_capabilities and ":" in line:
            key, _, value = line.partition(":")
            capabilities[key.strip()] = value.strip()

    assert capabilities, "CURRENT_STATE.yaml 缺少 capabilities 段"
    for name in IMPLEMENTED_PACKAGES:
        assert capabilities.get(name) == "YES", f"已实现的 {name} 能力就绪度应为 YES"
    # 阶段 4 第二部分推进到 spatial + decision + loop；
    # 2026-11-29 参考数据源解包成功后 knowledge 有了权威数据职责，故移出。
    # quality / webui / cli 仍必须是 NO（不越阶段实现）。
    for name in ("quality", "webui", "cli"):
        assert capabilities.get(name) == "NO", f"未实现阶段的 {name} 能力就绪度必须为 NO"


def test_no_undeclared_third_party_runtime_imports() -> None:
    """运行时第三方库必须在 pyproject 声明；pydirectinput 只在 input 包。"""
    data = tomllib.loads(_read_text(ROOT / "pyproject.toml"))
    requirements = list(data["project"]["dependencies"])
    for extra in data["project"]["optional-dependencies"].values():
        requirements += list(extra)
    declared = {
        dep.split(">")[0].split("<")[0].split("=")[0].split(";")[0].strip()
        for dep in requirements
    }
    stdlib = set(sys.stdlib_module_names)
    local_packages = _package_dirs() | {"tests"}
    offenders: list[str] = []
    for source_file in ROOT.rglob("*.py"):
        relative = source_file.relative_to(ROOT)
        if set(relative.parts[:-1]) & {".venv", ".venv2", ".tmp", "build", "dist"}:
            continue
        tree = ast.parse(_read_text(source_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module.split(".")[0]]
            else:
                continue
            for module in modules:
                if module in stdlib or module in local_packages or module == "__future__":
                    continue
                if IMPORT_ALIASES.get(module, module) not in declared:
                    offenders.append(f"{relative}: {module}")
    assert not offenders, f"出现未声明依赖：{sorted(set(offenders))}"


def test_pydirectinput_confined_to_input_package() -> None:
    """硬约束 2：pydirectinput 只在 input/ 包内出现（tests 允许做断言引用）。"""
    offenders: list[str] = []
    for source_file in ROOT.rglob("*.py"):
        relative = source_file.relative_to(ROOT)
        if set(relative.parts[:-1]) & {".venv", ".venv2", ".tmp", "build", "dist"}:
            continue
        if relative.parts[0] == "tests":
            continue
        if "pydirectinput" in _read_text(source_file) and relative.parts[0] != "input":
            offenders.append(str(relative))
    assert not offenders, f"input 包之外引入 pydirectinput：{offenders}"


@pytest.mark.windows_smoke
@pytest.mark.skipif(sys.platform != "win32", reason="Windows 专用冒烟")
def test_windows_placeholder_smoke() -> None:
    """Windows 冒烟：阶段 4 确认截图、感知与空间层已就绪（真实窗口冒烟需人工在场）。"""
    state = _public_state_text()
    assert "stage: stage4_spatial_decision" in state
    assert (ROOT / "capture" / "windows.py").is_file()
    assert (ROOT / "perception" / "detector.py").is_file()
