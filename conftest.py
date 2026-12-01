"""pytest 全局配置与测试环境适配。

Windows 沙箱下 `mkdir(mode=0o700)` 会生成不可访问的目录
============================================================

**现象**：所有使用 `tmp_path` / `tmp_path_factory` 的测试在 setup 阶段报
`PermissionError: [WinError 5] 拒绝访问。`，错误栈指向
`_pytest/tmpdir.py` 里的 `path.mkdir(mode=0o700)`。

**实测复现**（2026-11-28，Python 3.14.7，本机沙箱）：

```text
d777 made with mode 0o777   -> listdir OK   acl=OK   (继承父目录权限)
d755 made with mode 0o755   -> listdir OK   acl=OK   (继承父目录权限)
d700 made with mode 0o700   -> listdir FAIL acl=FAIL (连 ACL 都读不到)
```

**原因**：Windows 上 `mode=0o700` 会让 Python 写一份**显式 DACL**（不继承父目录），
而该 DACL 只授予「进程用户 SID」。在受限令牌（沙箱）下，有效令牌里的 SID
与 DACL 里写的 SID 对不上，于是连目录的 ACL 都读不出来——
目录一旦建出来就等于**永久锁死**，删都删不掉（D5 的 `pytest-cache-files-*` 就是这么来的）。

**为什么在 conftest 里修而不是改 pytest**：这是测试基础设施的适配，
不该改动第三方包。且 `0o700` 在 Windows 上本来就没有 Unix 那种语义，
退回 `0o777`（= 继承父目录权限）是平台默认行为，不降低任何真实安全性。

**自动探测**：下面先实测一次「用 0o700 建目录再列目录」，**只有真的失败时**
才打补丁。在权限正常的机器与 Linux CI 上，这个文件完全不生效。
"""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile
from pathlib import Path


def _mkdir_0700_is_broken() -> bool:
    """实测当前环境里 `mkdir(mode=0o700)` 是否可用。

    返回 True 表示「建得出来但读不了」，需要在测试进程里规避。
    """
    probe = Path(tempfile.mkdtemp(prefix="mp-mode-probe-"))
    target = probe / "d700"
    try:
        target.mkdir(mode=0o700)
        try:
            list(target.iterdir())
        except PermissionError:
            return True
        return False
    except OSError:
        return True
    finally:
        shutil.rmtree(probe, ignore_errors=True)


if sys.platform == "win32" and _mkdir_0700_is_broken():
    _orig_mkdir = pathlib.Path.mkdir

    def _mkdir_ignoring_mode(self, mode=0o777, parents=False, exist_ok=False):
        """忽略 mode 参数：Windows 上用平台默认（继承父目录权限）。

        只替换 mode，其余参数语义与 `pathlib.Path.mkdir` 完全一致，
        因此 pytest 的 `parents=` / `exist_ok=` 逻辑不受影响。
        """
        return _orig_mkdir(self, 0o777, parents=parents, exist_ok=exist_ok)

    pathlib.Path.mkdir = _mkdir_ignoring_mode

    print(
        "[conftest] 检测到 mkdir(mode=0o700) 在本机不可用，已改用 0o777（继承父目录权限）。"
        " 详见 tests/conftest.py 顶部说明。",
        flush=True,
    )
