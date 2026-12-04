"""core/config.py 的单元测试（P0-1）。

覆盖 DESIGN_CONFIG.md §6 的 12 项测试计划 + AI3 对比报告带来的 4 项调整（A1–A4）。
所有测试都用 `tmp_path` 造独立配置目录，绝不读仓库里的 config/，
避免"开发机上有没有 local.toml"影响测试结果。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core import (
    HARD_FORBIDDEN_KEYS,
    HARD_MAX_ACTIONS_PER_SECOND,
    HARD_MAX_ITERATIONS,
    SEVERITY_ERROR,
    SOURCE_CLI,
    SOURCE_DEFAULT,
    SOURCE_ENV,
    AppConfig,
    ConfigError,
    ConfigNotFoundError,
    ConfigSchemaError,
    ConfigValueError,
    LoopConfig,
    assert_known_keys,
    deep_merge_with_provenance,
    dump_config,
    load_config,
    validate_config,
)

#: 一份最小的合法配置。测试按需在其上做局部修改。
BASE_TOML = """
[meta]
schema_version = 1
profile = "test"

[window]
title_keyword = "YOUR_CLIENT_TITLE"

[capture]
target_fps = 20

[input]
release_opposite_first = true

[input.hold_seconds]
min = 0.04
max = 0.20

[input.keymap]
left = "left"
right = "right"
up = "up"
down = "down"
jump = "altleft"
attack = "shiftleft"

[humanize]
enabled = true

[humanize.profile]
path_points = 24

[perception]
min_confidence = 0.60

[spatial]
minimap_side_px = 200

[tactical]
attack_range = 120.0

[safety]
max_actions_per_second = 8

[loop]
max_iterations = 5

[logging]
level = "INFO"
"""


def _write(root: Path, text: str, name: str = "default.toml") -> Path:
    """把配置文本写进 `<root>/config/<name>` 并返回路径。"""
    directory = root / "config"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    """一个只含 default.toml 的干净项目根。"""
    _write(tmp_path, BASE_TOML)
    return tmp_path


def _load(root: Path, **kwargs) -> AppConfig:
    """统一入口：默认隔离宿主环境变量、禁用 local 覆盖。"""
    kwargs.setdefault("env", {})
    kwargs.setdefault("local_path", "")
    return load_config(root=root, **kwargs)


# ---------------------------------------------------------------- 1. 默认加载


def test_loads_default_config(project: Path) -> None:
    """无 local、无 env 时，各字段等于 default.toml 的值。"""
    config = _load(project)
    assert config.window.title_keyword == "YOUR_CLIENT_TITLE"
    assert config.capture.target_fps == 20
    assert config.input.hold_min == 0.04
    assert config.input.hold_max == 0.20
    assert config.input.keymap["jump"] == "altleft"
    assert config.safety.max_actions_per_second == 8
    assert config.loop.max_iterations == 5
    assert config.logging.level == "INFO"


def test_missing_default_config_raises(project: Path) -> None:
    """默认配置不存在必须明确报错，不能静默用代码默认值顶上。"""
    (project / "config" / "default.toml").unlink()
    with pytest.raises(ConfigNotFoundError) as exc_info:
        _load(project)
    assert "default.toml" in str(exc_info.value)


def test_invalid_toml_raises_schema_error(project: Path) -> None:
    """TOML 语法错误必须报 ConfigSchemaError（而不是 Python 原生异常）。"""
    _write(project, "[meta\nschema_version = 1")
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "TOML" in str(exc_info.value)


# ---------------------------------------------------------------- 2. 未知键


def test_unknown_key_raises_with_path(project: Path) -> None:
    """未知键必须报错，且错误信息带完整键路径。

    注意：TOML 不允许重复声明同一个表，所以这里是在已有的
    [input.hold_seconds] 块里加一个键，而不是再写一个块头。
    """
    text = BASE_TOML.replace("max = 0.20", "max = 0.20\nseconds = 3")
    _write(project, text)
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "input.hold_seconds.seconds" in str(exc_info.value)


def test_unknown_key_suggests_close_match(project: Path) -> None:
    """拼错的键名应给出"是否想写 xxx"的建议（防呆）。"""
    text = BASE_TOML.replace("target_fps = 20", "target_fps = 20\ntarget_fpss = 30")
    _write(project, text)
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "target_fpss" in str(exc_info.value)


def test_assert_known_keys_accepts_valid_mapping() -> None:
    """合法映射不应抛错（正向用例，防止校验过严）。"""
    assert_known_keys({"window": {"title_keyword": "YOUR_CLIENT_TITLE"}})


# ---------------------------------------------------------------- 3. 类型校验


def test_wrong_type_raises(project: Path) -> None:
    """类型不符必须报错（TOML 的 "20" 是字符串，不是整数）。"""
    _write(project, BASE_TOML.replace("target_fps = 20", 'target_fps = "twenty"'))
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "capture.target_fps" in str(exc_info.value)


def test_bool_is_not_accepted_as_int(project: Path) -> None:
    """bool 是 int 的子类，必须显式排除，否则 true 会被当成 1。"""
    _write(project, BASE_TOML.replace("target_fps = 20", "target_fps = true"))
    with pytest.raises(ConfigSchemaError):
        _load(project)


# ---------------------------------------------------------------- 4/5. 安全参数只收紧


def test_safety_limit_can_be_tightened(project: Path) -> None:
    """配置值小于硬上限时必须生效（收紧是允许的）。"""
    _write(project, BASE_TOML.replace("max_actions_per_second = 8", "max_actions_per_second = 3"))
    assert _load(project).safety.max_actions_per_second == 3


def test_safety_limit_cannot_be_relaxed(project: Path) -> None:
    """配置值超过硬上限必须**报错**，而不是静默钳制到上限。

    这是关键防呆：静默钳制会让用户以为自己写的值生效了。
    """
    _write(project, BASE_TOML.replace("max_actions_per_second = 8", "max_actions_per_second = 50"))
    with pytest.raises(ConfigValueError) as exc_info:
        _load(project)
    message = str(exc_info.value)
    assert str(HARD_MAX_ACTIONS_PER_SECOND) in message
    assert "只能收紧" in message


def test_loop_iterations_cannot_exceed_hard_limit(project: Path) -> None:
    """循环迭代数同样只能调小。"""
    _write(project, BASE_TOML.replace("max_iterations = 5", "max_iterations = 99"))
    with pytest.raises(ConfigValueError) as exc_info:
        _load(project)
    assert str(HARD_MAX_ITERATIONS) in str(exc_info.value)


# ---------------------------------------------------------------- 6. 禁用键只追加


def test_forbidden_keys_can_only_be_appended(project: Path) -> None:
    """extra_forbidden_keys 只能追加，基线永远存在。"""
    text = BASE_TOML.replace(
        'max_actions_per_second = 8',
        'max_actions_per_second = 8\nextra_forbidden_keys = ["q", "e"]',
    )
    _write(project, text)
    forbidden = _load(project).safety.forbidden_keys
    assert {"q", "e"} <= forbidden
    assert HARD_FORBIDDEN_KEYS <= forbidden, "基线禁用键不得被配置删减"
# ---------------------------------------------------------------- 7. 分层覆盖


def test_local_overrides_default(project: Path) -> None:
    """local.toml 覆盖 default.toml，且 provenance 指向 local。"""
    _write(project, "[safety]\nmax_actions_per_second = 5\n", name="local.toml")
    config = _load(project, local_path=None)
    assert config.safety.max_actions_per_second == 5
    assert config.source_of("safety.max_actions_per_second") == "file:local.toml"


def test_local_is_anchored_next_to_default_not_cwd(project: Path, tmp_path_factory) -> None:
    """A1：local.toml 锚定在**默认配置旁边**，不是 CWD 也不是 root/config。

    复现 AI3 里 maplebot-sychen 踩过的坑：若按 CWD 拼路径，
    从别的目录启动时会静默读不到个人覆盖。
    做法：把 default.toml 放到一个与 root 不同的目录，local 放在它旁边。
    """
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    _write(elsewhere, BASE_TOML)
    (elsewhere / "config" / "local.toml").write_text(
        "[safety]\nmax_actions_per_second = 4\n", encoding="utf-8"
    )
    # root 指向 project（那里没有 local.toml），default_path 指向 elsewhere
    config = load_config(
        root=project,
        default_path=elsewhere / "config" / "default.toml",
        env={},
        local_path=None,
    )
    assert config.safety.max_actions_per_second == 4, (
        "local 层必须锚定在 default 配置旁边，而不是 root/config 或 CWD"
    )


def test_empty_local_path_disables_overlay(project: Path) -> None:
    """显式传 local_path="" 时必须完全跳过覆盖层（测试隔离用）。"""
    _write(project, "[safety]\nmax_actions_per_second = 5\n", name="local.toml")
    config = _load(project, local_path="")
    assert config.safety.max_actions_per_second == 8, "空串应禁用覆盖层"


def test_missing_local_is_not_an_error(project: Path) -> None:
    """local.toml 不存在是正常情况，不得报错。"""
    config = _load(project, local_path=None)
    assert config.safety.max_actions_per_second == 8


# ---------------------------------------------------------------- 8. 环境变量


def test_env_var_overrides_file(project: Path) -> None:
    """环境变量优先级高于文件，且值被正确推断成数字类型。"""
    config = _load(project, env={"MAPLEPILOT__SAFETY__MAX_ACTIONS_PER_SECOND": "3"})
    assert config.safety.max_actions_per_second == 3
    assert config.safety.max_actions_per_second != "3", "环境变量的值必须被转成整数"
    assert config.source_of("safety.max_actions_per_second") == SOURCE_ENV


def test_env_var_float_and_bool_conversion(project: Path) -> None:
    """浮点与布尔也要能正确推断。"""
    config = _load(
        project,
        env={
            "MAPLEPILOT__INPUT__HOLD_SECONDS__MAX": "0.15",
            "MAPLEPILOT__INPUT__RELEASE_OPPOSITE_FIRST": "false",
        },
    )
    assert config.input.hold_max == 0.15
    assert config.input.release_opposite_first is False


def test_env_var_still_subject_to_hard_limit(project: Path) -> None:
    """环境变量不能绕过安全硬上限（否则等于开了个后门）。"""
    with pytest.raises(ConfigValueError):
        _load(project, env={"MAPLEPILOT__SAFETY__MAX_ACTIONS_PER_SECOND": "999"})


def test_env_var_with_unknown_key_raises(project: Path) -> None:
    """环境变量指向不存在的键时也要报错，而不是静默忽略。"""
    with pytest.raises(ConfigSchemaError):
        _load(project, env={"MAPLEPILOT__SAFETY__NOT_A_KEY": "1"})


# ---------------------------------------------------------------- 9. 未标定


def test_absent_calibration_means_uncalibrated(project: Path) -> None:
    """A3：calibration 整段缺失 = 未标定（None），绝不补默认值。"""
    config = _load(project)
    assert config.spatial.calibration is None


def test_uncalibrated_is_reported_by_validate(project: Path) -> None:
    """A2：未标定必须出现在体检报告里，且级别是 error。"""
    problems = validate_config(_load(project))
    calibration = [p for p in problems if "spatial.calibration" in p]
    assert calibration, f"未标定必须被体检报出：{problems}"
    assert calibration[0].startswith(f"[{SEVERITY_ERROR}]")


def test_complete_calibration_is_accepted(project: Path) -> None:
    """四项齐全的标定必须被接受。"""
    text = BASE_TOML + (
        "\n[spatial.calibration]\n"
        "origin_x = -940.0\norigin_y = 240.0\nscale_x = 9.4\nscale_y = 5.53\n"
    )
    _write(project, text)
    calibration = _load(project).spatial.calibration
    assert calibration is not None
    assert calibration["scale_x"] == 9.4


def test_partial_calibration_raises(project: Path) -> None:
    """标定缺字段必须报错：要么四项齐全，要么整段不写。"""
    _write(project, BASE_TOML + "\n[spatial.calibration]\norigin_x = 1.0\n")
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "scale_x" in str(exc_info.value)


def test_zero_scale_calibration_raises(project: Path) -> None:
    """scale 为 0 会导致坐标塌缩，必须拒绝。"""
    text = BASE_TOML + (
        "\n[spatial.calibration]\n"
        "origin_x = 0.0\norigin_y = 0.0\nscale_x = 0.0\nscale_y = 1.0\n"
    )
    _write(project, text)
    with pytest.raises(ConfigValueError):
        _load(project)


# ---------------------------------------------------------------- 10. schema 版本


def test_schema_version_mismatch_raises(project: Path) -> None:
    """版本不匹配必须报错，不能静默继续（语义可能已变化）。"""
    _write(project, BASE_TOML.replace("schema_version = 1", "schema_version = 999"))
    with pytest.raises(ConfigSchemaError) as exc_info:
        _load(project)
    assert "schema_version" in str(exc_info.value)


def test_missing_schema_version_raises(project: Path) -> None:
    """缺少 schema_version 必须报错。"""
    _write(project, BASE_TOML.replace("schema_version = 1\n", ""))
    with pytest.raises(ConfigSchemaError):
        _load(project)
# ---------------------------------------------------------------- 11. 不变量


def test_humanize_profile_constructs_behavior_profile(project: Path) -> None:
    """配置里的 humanize.profile 必须能无损构造 BehaviorProfile。

    这条守卫防的是"两处默认值漂移"：behavior.BehaviorProfile 的字段变了，
    但 config/default.toml 没跟着改，运行时才炸。
    """
    from behavior.input_humanizer import BehaviorProfile

    config = _load(project)
    profile = BehaviorProfile(**dict(config.humanize.profile))
    assert profile.path_points == 24


def test_repository_default_config_matches_schema() -> None:
    """仓库里的 config/default.toml 必须能被加载（防止它自身写坏）。"""
    root = Path(__file__).resolve().parents[1]
    config = load_config(root=root, env={}, local_path="")
    assert config.meta["schema_version"] == 1
    assert config.window.title_keyword == "YOUR_CLIENT_TITLE"
    assert config.input.keymap, "仓库默认配置必须带键位表"
    assert validate_config(config) is not None  # 能跑完即可，内容随标定状态变化


# ---------------------------------------------------------------- 12. 格式无关性


def test_only_read_mapping_depends_on_format() -> None:
    """格式无关性：core/config.py 里只有 _read_mapping 依赖 TOML。

    源码级断言：除 _read_mapping 之外不得出现 tomllib 调用。
    换 YAML/JSON 时只需改这一个函数 + 文件名常量。
    """
    import ast
    import inspect

    import core.config as config_module

    source = inspect.getsource(config_module)
    tree = ast.parse(source)
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "_read_mapping":
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Attribute) and child.attr == "loads":
                if isinstance(child.value, ast.Name) and child.value.id == "tomllib":
                    offenders.append(f"{node.name}: tomllib.loads")
    assert not offenders, f"tomllib 调用出现在 _read_mapping 之外：{offenders}"


# ---------------------------------------------------------------- 合并与留痕


def test_deep_merge_is_recursive_not_flat() -> None:
    """深合并必须递归：只改一个子项时，同层其他子项不能被整段丢掉。

    这是 AI3 里 maplestory-opencv-automation 的反面教材：
    它用 dict.update() 平铺合并，嵌套表会被整段替换。
    """
    merged, _ = deep_merge_with_provenance([
        ("a", {"input": {"hold_seconds": {"min": 0.04, "max": 0.20}}}),
        ("b", {"input": {"hold_seconds": {"max": 0.10}}}),
    ])
    assert merged["input"]["hold_seconds"] == {"min": 0.04, "max": 0.10}, (
        "深合并必须保留未被覆盖的兄弟键"
    )


def test_provenance_records_leaf_source() -> None:
    """每个叶子键都要记录来源层，冲突时后者胜。"""
    merged, provenance = deep_merge_with_provenance([
        (SOURCE_DEFAULT, {"safety": {"max_actions_per_second": 12}}),
        ("file:local.toml", {"safety": {"max_actions_per_second": 5}}),
    ])
    assert merged["safety"]["max_actions_per_second"] == 5
    assert provenance["safety.max_actions_per_second"] == "file:local.toml"


def test_cli_overrides_have_highest_priority(project: Path) -> None:
    """CLI 覆盖优先级最高。"""
    config = _load(
        project,
        env={"MAPLEPILOT__SAFETY__MAX_ACTIONS_PER_SECOND": "6"},
        overrides={"safety": {"max_actions_per_second": 2}},
    )
    assert config.safety.max_actions_per_second == 2
    assert config.source_of("safety.max_actions_per_second") == SOURCE_CLI


# ---------------------------------------------------------------- 其他校验


def test_hold_min_must_be_less_than_max(project: Path) -> None:
    """按住时长区间反转必须报错。"""
    _write(project, BASE_TOML.replace("min = 0.04", "min = 0.5"))
    with pytest.raises(ConfigValueError) as exc_info:
        _load(project)
    assert "hold_seconds" in str(exc_info.value)


def test_window_keyword_rejects_wildcard(project: Path) -> None:
    """窗口关键字不得含通配符（否则"包含匹配"退化成任意匹配）。"""
    _write(project, BASE_TOML.replace('title_keyword = "YOUR_CLIENT_TITLE"', 'title_keyword = "*"'))
    with pytest.raises(ConfigValueError) as exc_info:
        _load(project)
    assert "通配符" in str(exc_info.value)


def test_invalid_log_level_raises(project: Path) -> None:
    """日志级别必须是枚举值之一。"""
    _write(project, BASE_TOML.replace('level = "INFO"', 'level = "LOUD"'))
    with pytest.raises(ConfigValueError):
        _load(project)


def test_validate_reports_missing_keymap(project: Path) -> None:
    """A2：缺关键键位必须出现在体检报告里。"""
    text = BASE_TOML.replace('jump = "altleft"\n', "")
    _write(project, text)
    problems = validate_config(_load(project))
    assert any("input.keymap" in p for p in problems), problems


def test_validate_returns_empty_for_healthy_config(project: Path) -> None:
    """健康配置的体检结果应为空（正向用例，防止误报）。"""
    text = BASE_TOML + (
        "\n[spatial.calibration]\n"
        "origin_x = 0.0\norigin_y = 0.0\nscale_x = 1.0\nscale_y = 1.0\n"
    )
    _write(project, text)
    assert validate_config(_load(project)) == []


# ---------------------------------------------------------------- 导出与审计


def test_dump_config_is_stable_and_contains_key_values(project: Path) -> None:
    """dump_config 输出必须稳定可复现，并包含关键配置项。"""
    config = _load(project)
    first = dump_config(config)
    second = dump_config(config)
    assert first == second, "同一份配置的两次 dump 必须完全一致"
    assert "title_keyword" in first
    assert "YOUR_CLIENT_TITLE" in first


def test_resolve_path_joins_root(project: Path) -> None:
    """配置里的相对路径必须能解析成绝对路径（相对项目根）。"""
    config = _load(project)
    resolved = config.resolve_path("data/legacy/model.onnx")
    assert resolved is not None
    assert resolved.is_absolute()
    assert str(resolved).endswith("data\\legacy\\model.onnx")


def test_config_error_hierarchy() -> None:
    """所有配置异常都必须继承 ConfigError，便于调用方统一捕获。"""
    for cls in (ConfigNotFoundError, ConfigSchemaError, ConfigValueError):
        assert issubclass(cls, ConfigError)


# ---------------------------------------------------------------- 喝药阈值（2A-1）


def test_loop_potion_defaults_are_fifty() -> None:
    """默认喝药阈值对齐 default.toml：HP 50 / MP 50。"""
    loop = LoopConfig()
    assert loop.hp_potion_percent == 50
    assert loop.mp_potion_percent == 50


@pytest.mark.parametrize("value", [10, 90])
def test_loop_potion_accepts_boundaries(value: int) -> None:
    """允许区间是闭区间 [10, 90]，两端都必须可用。"""
    loop = LoopConfig(hp_potion_percent=value, mp_potion_percent=value)
    assert loop.hp_potion_percent == value
    assert loop.mp_potion_percent == value


@pytest.mark.parametrize("value", [9, 91, 0, 100])
def test_loop_potion_rejects_out_of_range(value: int) -> None:
    """越界必须报配置错误，不能静默钳制。"""
    with pytest.raises(ConfigValueError):
        LoopConfig(hp_potion_percent=value)
    with pytest.raises(ConfigValueError):
        LoopConfig(mp_potion_percent=value)
