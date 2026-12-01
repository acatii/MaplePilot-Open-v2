"""进程完整性级别检测（Windows UIPI 注入前置判定）。

为什么需要
----------
客户端以 High 完整性级别运行时，Windows UIPI 只允许向"同等或更低"级别的进程
注入输入。普通权限进程的 SendInput 会被系统**静默丢弃**（既不报错也不返回失败），
因此注入前必须自检完整性级别。

历史 bug（已修，勿回退）
------------------------
1. **枚举值写错**：GetTokenInformation 的 TokenIntegrityLevel 是 **25**，不是 18。
   18 是 TokenElevationType，返回一个 DWORD 枚举（1=default / 2=full / 3=limited），
   **不是 SID 指针**。把 18 的返回缓冲当成 TOKEN_MANDATORY_LABEL 去解引用，
   等于把一个小整数当指针用，后续 GetSidSubAuthorityCount 必然失败，
   函数返回 None，于是管理员也被判成"非管理员"。
2. **未声明 argtypes/restype**：ctypes 默认把 Python int 按 C int（32 位）传参。
   GetCurrentProcess() 返回的伪句柄是 -1（0xFFFFFFFFFFFFFFFF），
   不声明 restype=HANDLE 时被截断成 0x00000000FFFFFFFF，
   OpenProcessToken 直接报 ERROR_INVALID_HANDLE(6)。

两者叠加的结果就是：明明在 High 管理员终端里，程序却坚持说"未达 High"。
本模块把这两点都钉死，并且**无论成功失败都给出可排错的原始值**
（SID 字符串 / RID 十六进制 / Win32 错误码），不再静默返回 None。

职责
----
- 读取**当前进程**的完整性级别，返回结构化结果（不抛异常）；
- 给出人类可读的级别名与可注入性判断。

输入
----
- 无（只读当前进程令牌）。

输出
----
- IntegrityInfo：RID、SID 字符串、级别名、错误信息、是否可读。

禁止事项
--------
- 禁止修改令牌、禁止提升权限（本模块只读）；
- 禁止在导入期触碰 Win32（保证非 Windows 平台可 import）；
- 禁止把"读不到"当成"级别低"而不给出原因（诊断信息必须外露）。
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Final

#: 读取令牌所需的最小权限。
TOKEN_QUERY: Final[int] = 0x0008

#: GetTokenInformation 的信息类：**25** = TokenIntegrityLevel。
#: 注意 18 是 TokenElevationType（返回 DWORD 枚举，不是 SID 指针），别写错。
TOKEN_INTEGRITY_LEVEL: Final[int] = 25

#: 完整性级别 RID -> 可读级别名（未收录的原样以十六进制显示，不猜测）。
INTEGRITY_RID_NAMES: Final[dict[int, str]] = {
    0x0000: "Untrusted",
    0x1000: "Low",
    0x2000: "Medium",
    0x2100: "MediumPlus",
    0x3000: "High",
    0x4000: "System",
    0x5000: "Protected",
}

#: High 完整性级别的 RID。
HIGH_INTEGRITY_RID: Final[int] = 0x3000

#: 允许向 High 客户端注入输入的级别名（客户端是 High，故 High 及以上）。
INJECTABLE_LEVELS: Final[frozenset[str]] = frozenset({"High", "System", "Protected"})


@dataclass(frozen=True, slots=True)
class IntegrityInfo:
    """当前进程的完整性级别读数。

    available=False 表示读取失败，原因在 error 里——调用方必须把
    error 打印出来，否则又会退化成"不知道为什么被拒"。
    """

    #: 完整性级别 RID（如 0x3000）；读不到为 None。
    rid: int | None
    #: SID 字符串（如 S-1-16-12288）；读不到为 None。
    sid: str | None
    #: 级别名（High / Medium / ...）；未知 RID 为十六进制文本。
    level_name: str
    #: 读取失败原因；成功为 None。
    error: str | None
    #: 是否成功读到级别。
    available: bool

    @property
    def injectable(self) -> bool:
        """是否达到可向 High 客户端注入输入的级别。"""
        return self.available and self.level_name in INJECTABLE_LEVELS

    @property
    def rid_text(self) -> str:
        """RID 的十六进制文本，便于排错时肉眼比对。"""
        return "unknown" if self.rid is None else f"0x{self.rid:04X}"


def level_name_for_rid(rid: int) -> str:
    """RID -> 级别名；未知值原样返回十六进制文本（不猜测成某个已知级别）。"""
    return INTEGRITY_RID_NAMES.get(rid, f"0x{rid:04X}")


def _unavailable(reason: str) -> IntegrityInfo:
    """构造"读取失败"的结果。"""
    return IntegrityInfo(
        rid=None, sid=None, level_name="Unknown", error=reason, available=False
    )


def read_integrity() -> IntegrityInfo:
    """读取当前进程完整性级别；任何失败都转成带原因的 IntegrityInfo。"""
    if sys.platform != "win32":
        return _unavailable(f"非 Windows 平台（{sys.platform}），无完整性级别概念")

    try:
        return _read_integrity_win32()
    except (OSError, AttributeError, ValueError) as exc:  # noqa: BLE001 - 诊断必须外露
        return _unavailable(f"{type(exc).__name__}: {exc}")


def _read_integrity_win32() -> IntegrityInfo:
    """Windows 实现：读 TokenIntegrityLevel 并解出 SID / RID。"""
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # 关键修复 2：显式声明签名，避免伪句柄 -1 被截断成 32 位而报
    # ERROR_INVALID_HANDLE(6)。
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)
    ):
        return _unavailable(f"OpenProcessToken 失败，Win32 错误 {ctypes.get_last_error()}")

    try:
        size = wintypes.DWORD(0)
        # 第一次调用只问长度（缓冲区传 NULL 是有意的，失败属正常）。
        advapi32.GetTokenInformation(
            token, TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(size)
        )
        if size.value == 0:
            return _unavailable(
                "GetTokenInformation(TokenIntegrityLevel) 未返回长度，"
                f"Win32 错误 {ctypes.get_last_error()}"
            )
        buffer = (ctypes.c_ubyte * size.value)()
        if not advapi32.GetTokenInformation(
            token,
            TOKEN_INTEGRITY_LEVEL,
            ctypes.cast(buffer, ctypes.c_void_p),
            size.value,
            ctypes.byref(size),
        ):
            return _unavailable(
                f"GetTokenInformation 读取失败，Win32 错误 {ctypes.get_last_error()}"
            )

        sid_ptr = _sid_from_mandatory_label(buffer)
        rid = _sid_last_sub_authority(advapi32, sid_ptr)
        sid_text = _sid_to_string(advapi32, kernel32, sid_ptr)
        return IntegrityInfo(
            rid=rid,
            sid=sid_text,
            level_name=level_name_for_rid(rid),
            error=None,
            available=True,
        )
    finally:
        kernel32.CloseHandle(token)


class _SidAndAttributes(ctypes.Structure):
    """SID_AND_ATTRIBUTES。"""

    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", ctypes.c_ulong)]


class _TokenMandatoryLabel(ctypes.Structure):
    """TOKEN_MANDATORY_LABEL：TokenIntegrityLevel 的返回结构。"""

    _fields_ = [("Label", _SidAndAttributes)]


def _sid_from_mandatory_label(buffer) -> int:
    """从 TOKEN_MANDATORY_LABEL 缓冲里取出 SID 指针。"""
    label = ctypes.cast(buffer, ctypes.POINTER(_TokenMandatoryLabel)).contents
    sid = label.Label.Sid
    if not sid:
        raise ValueError("TOKEN_MANDATORY_LABEL.Label.Sid 为空指针")
    return int(sid)


def _sid_last_sub_authority(advapi32, sid: int) -> int:
    """取 SID 的最后一个子权限值——完整性级别就编码在这里。"""
    advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    advapi32.GetSidSubAuthority.restype = ctypes.POINTER(ctypes.c_ulong)

    count_ptr = advapi32.GetSidSubAuthorityCount(sid)
    if not count_ptr:
        raise ValueError("GetSidSubAuthorityCount 返回空指针")
    count = count_ptr[0]
    if count < 1:
        raise ValueError(f"SID 子权限个数异常：{count}")
    rid_ptr = advapi32.GetSidSubAuthority(sid, count - 1)
    if not rid_ptr:
        raise ValueError("GetSidSubAuthority 返回空指针")
    return int(rid_ptr[0])


def _sid_to_string(advapi32, kernel32, sid: int) -> str | None:
    """SID -> 字符串（失败返回 None，不因此否定已读到的 RID）。"""
    try:
        advapi32.ConvertSidToStringSidW.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_wchar_p),
        ]
        advapi32.ConvertSidToStringSidW.restype = ctypes.c_int
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p
        raw = ctypes.c_wchar_p()
        if not advapi32.ConvertSidToStringSidW(sid, ctypes.byref(raw)):
            return None
        try:
            return raw.value
        finally:
            if raw:
                kernel32.LocalFree(ctypes.cast(raw, ctypes.c_void_p))
    except (OSError, AttributeError):
        return None


def is_high_integrity() -> bool:
    """当前进程是否达到可注入 High 客户端的完整性级别。"""
    return read_integrity().injectable


def format_integrity(info: IntegrityInfo) -> str:
    """把读数格式化成一行可排错的诊断文本。"""
    if not info.available:
        return f"完整性级别：读取失败（{info.error}）"
    return (
        f"完整性级别：{info.level_name}"
        f"（RID={info.rid_text}, SID={info.sid or 'unknown'}）"
    )


__all__ = [
    "HIGH_INTEGRITY_RID",
    "INJECTABLE_LEVELS",
    "INTEGRITY_RID_NAMES",
    "TOKEN_INTEGRITY_LEVEL",
    "TOKEN_QUERY",
    "IntegrityInfo",
    "format_integrity",
    "is_high_integrity",
    "level_name_for_rid",
    "read_integrity",
]
