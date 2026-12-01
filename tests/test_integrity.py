"""阶段 4 第四部分：进程完整性级别检测测试。

覆盖三个真实 bug（都曾导致"管理员被判成非管理员"）：

1. **信息类写错**：TokenIntegrityLevel 是 25，不是 18。18 是 TokenElevationType，
   返回 DWORD 枚举而非 SID 指针，把它的缓冲当 TOKEN_MANDATORY_LABEL 解引用
   必然失败。本测试钉死常量值，防止有人"顺手改回去"。
2. **未声明 ctypes 签名**：伪句柄 -1 被截断成 32 位，OpenProcessToken 报
   ERROR_INVALID_HANDLE(6)。本测试断言读到的是真实 SID（S-1-16-*）。
3. **诊断缺失**：读取失败时必须带原因，不能静默返回 None 让人无从排查。
"""

from __future__ import annotations

import sys

import pytest

from input.integrity import (
    HIGH_INTEGRITY_RID,
    INJECTABLE_LEVELS,
    INTEGRITY_RID_NAMES,
    TOKEN_INTEGRITY_LEVEL,
    IntegrityInfo,
    format_integrity,
    is_high_integrity,
    level_name_for_rid,
    read_integrity,
)

WINDOWS_ONLY = pytest.mark.skipif(
    sys.platform != "win32", reason="完整性级别是 Windows 概念"
)


def test_token_integrity_level_is_25_not_18() -> None:
    """信息类必须是 25。

    18 是 TokenElevationType（DWORD 枚举 1/2/3），不是 SID 指针；
    用 18 去解 TOKEN_MANDATORY_LABEL 是本次线上事故的直接原因。
    """
    assert TOKEN_INTEGRITY_LEVEL == 25
    assert TOKEN_INTEGRITY_LEVEL != 18


def test_high_integrity_rid_matches_windows_value() -> None:
    """High 的 RID 是 0x3000（S-1-16-12288），与 whoami 输出一致。"""
    assert HIGH_INTEGRITY_RID == 0x3000
    assert 0x3000 == 12288
    assert INTEGRITY_RID_NAMES[HIGH_INTEGRITY_RID] == "High"


def test_injectable_levels_cover_high_and_above() -> None:
    """可注入级别必须是 High 及以上，绝不能包含 Medium/Low。"""
    assert "High" in INJECTABLE_LEVELS
    assert "System" in INJECTABLE_LEVELS
    assert "Medium" not in INJECTABLE_LEVELS
    assert "Low" not in INJECTABLE_LEVELS


@pytest.mark.parametrize(
    ("rid", "expected"),
    [
        (0x0000, "Untrusted"),
        (0x1000, "Low"),
        (0x2000, "Medium"),
        (0x2100, "MediumPlus"),
        (0x3000, "High"),
        (0x4000, "System"),
        (0x5000, "Protected"),
    ],
)
def test_level_name_for_known_rids(rid: int, expected: str) -> None:
    """已知 RID 映射到标准级别名。"""
    assert level_name_for_rid(rid) == expected


def test_unknown_rid_is_reported_not_guessed() -> None:
    """未知 RID 原样以十六进制显示，绝不猜测成某个已知级别。

    猜测会让"读数异常"被伪装成"级别正常/不正常"，掩盖真实问题。
    """
    assert level_name_for_rid(0x1234) == "0x1234"
    assert level_name_for_rid(0x1234) not in INJECTABLE_LEVELS


def test_integrity_info_reports_rid_as_hex() -> None:
    """RID 以十六进制暴露，便于和 whoami 的 S-1-16-12288 对照。"""
    info = IntegrityInfo(
        rid=0x3000, sid="S-1-16-12288", level_name="High", error=None, available=True
    )
    assert info.rid_text == "0x3000"
    assert info.injectable is True


def test_integrity_info_unavailable_is_not_injectable() -> None:
    """读不到级别时一律按不可注入处理（安全侧默认）。"""
    info = IntegrityInfo(
        rid=None, sid=None, level_name="Unknown", error="boom", available=False
    )
    assert info.injectable is False
    assert info.rid_text == "unknown"


def test_format_integrity_surfaces_failure_reason() -> None:
    """读取失败必须把原因打印出来——静默 None 正是本次排错困难的根源。"""
    info = IntegrityInfo(
        rid=None, sid=None, level_name="Unknown", error="OpenProcessToken 失败", available=False
    )
    text = format_integrity(info)
    assert "读取失败" in text
    assert "OpenProcessToken 失败" in text


def test_format_integrity_includes_rid_and_sid() -> None:
    """成功时同时给出级别名、RID、SID，便于肉眼比对。"""
    info = IntegrityInfo(
        rid=0x1000, sid="S-1-16-4096", level_name="Low", error=None, available=True
    )
    text = format_integrity(info)
    assert "Low" in text
    assert "0x1000" in text
    assert "S-1-16-4096" in text


@WINDOWS_ONLY
def test_read_integrity_returns_real_sid_on_windows() -> None:
    """真实读取：必须拿到 S-1-16-* 形式的完整性 SID。

    这条是 bug 2 的回归护栏：若 ctypes 签名没声明好，伪句柄被截断，
    OpenProcessToken 会失败，available 变 False，SID 为 None。
    """
    info = read_integrity()
    assert info.available, f"读取失败：{info.error}"
    assert info.rid is not None
    assert info.sid is not None, "读到 RID 却读不到 SID，说明签名声明仍有问题"
    assert info.sid.startswith("S-1-16-"), f"不是完整性 SID：{info.sid}"


@WINDOWS_ONLY
def test_read_integrity_rid_matches_sid_tail() -> None:
    """RID 必须等于 SID 最后一段（S-1-16-12288 -> 0x3000）。"""
    info = read_integrity()
    assert info.available, f"读取失败：{info.error}"
    assert info.sid is not None and info.rid is not None
    tail = int(info.sid.rsplit("-", 1)[1])
    assert tail == info.rid
    assert info.level_name == level_name_for_rid(info.rid)


@WINDOWS_ONLY
def test_is_high_integrity_is_consistent_with_read_integrity() -> None:
    """is_high_integrity 与 read_integrity 的判定必须一致（单一事实来源）。"""
    info = read_integrity()
    assert is_high_integrity() is info.injectable


def test_non_windows_reports_reason_instead_of_silent_none() -> None:
    """非 Windows 平台也要给出原因，而不是静默返回不可用。"""
    if sys.platform == "win32":
        pytest.skip("仅在非 Windows 平台验证")
    info = read_integrity()
    assert info.available is False
    assert info.error is not None
    assert "非 Windows" in info.error
