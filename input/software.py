"""pydirectinput 实现的后端（MVP 默认后端）。

硬约束 2：全项目只有本包（input/）允许接触 pydirectinput；其余任何包只能
通过 InputBackend 接口发起输入。本文件是 pydirectinput 的唯一引用点。
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from .backend import (
    InputBackend,
    InputBackendError,
    InputInjectionError,
    ScreenBounds,
)

LOGGER = logging.getLogger(__name__)


def load_pydirectinput() -> Any:
    """延迟加载 pydirectinput；非 Windows 或未安装时给出明确错误。"""
    if sys.platform != "win32":
        raise InputBackendError(f"software 后端仅支持 Windows，当前平台：{sys.platform}")
    try:
        import pydirectinput
    except Exception as exc:  # noqa: BLE001 - 导入失败必须原样上报，禁止静默吞掉
        raise InputBackendError(f"无法加载 pydirectinput：{exc}") from exc
    return pydirectinput


class SoftwareInputBackend(InputBackend):
    """基于 pydirectinput 的软件输入后端。

    module 参数用于测试注入（传入实现 keyDown/keyUp/moveTo/click 的假模块），
    生产环境传 None 时按需加载 pydirectinput。
    """

    def __init__(
        self,
        bounds: ScreenBounds,
        *,
        module: Any | None = None,
        supported_keys: frozenset[str] | None = None,
        pause: float = 0.0,
    ) -> None:
        super().__init__(bounds, supported_keys=supported_keys)
        self._pdi = load_pydirectinput() if module is None else module
        self._pressed: set[str] = set()
        # pydirectinput 自带 0.1s 固定 PAUSE，会覆盖 behavior 层的节奏控制，置为 0；
        # FAILSAFE 保持库默认开启（鼠标甩到左上角即中断），不关闭。
        if hasattr(self._pdi, "PAUSE"):
            self._pdi.PAUSE = pause

    @property
    def pressed_keys(self) -> frozenset[str]:
        """当前处于按下状态的按键（只读快照）。"""
        return frozenset(self._pressed)

    def _check_injection(self, result: object, *, action: str, key: str) -> None:
        """校验底层注入结果，失败即抛 InputInjectionError（绝不静默吞掉）。

        pydirectinput 的 keyDown / keyUp 返回 bool（insertedEvents == expectedEvents）：
          - True  注入成功；
          - False SendInput 未注入全部事件，典型成因是 Windows UIPI 拦截
                  （目标窗口完整性级别更高，事件被直接丢弃且不报错）；
          - None  按键名不在 KEYBOARD_MAPPING 内，库提前 return，静默无效。
        """
        if result is True:
            return
        if result is None:
            reason = "按键名不在 pydirectinput 的 KEYBOARD_MAPPING 内，底层静默返回 None"
        elif result is False:
            reason = (
                "SendInput 未能注入全部事件（返回 False）；常见原因是目标窗口完整性级别更高，"
                "被 Windows UIPI 拦截，事件被系统直接丢弃且不报错"
            )
        else:
            reason = f"底层返回了非预期值 {result!r}"
        raise InputInjectionError(f"{action}按键 {key!r} 失败：{reason}")

    def press(self, key: str) -> None:
        self._assert_running()
        self._assert_unlocked()
        normalized = self._check_key(key)
        self._check_injection(self._pdi.keyDown(normalized), action="按下", key=normalized)
        self._pressed.add(normalized)

    def release(self, key: str) -> None:
        self._assert_running()
        self._assert_unlocked()
        normalized = self._check_key(key)
        self._check_injection(self._pdi.keyUp(normalized), action="释放", key=normalized)
        self._pressed.discard(normalized)

    def move(self, x: int, y: int) -> None:
        self._assert_running()
        self._assert_unlocked()
        px, py = self._check_point(x, y)
        self._pdi.moveTo(px, py, _pause=False)

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._assert_running()
        self._assert_unlocked()
        px, py = self._check_point(x, y)
        btn = self._check_button(button)
        self._pdi.click(x=px, y=py, button=btn, _pause=False)

    def _release_all_physical(self) -> None:
        """释放所有已按下的键；锁定路径也走这里，保证急停真的松手。"""
        for key in sorted(self._pressed):
            try:
                if self._pdi.keyUp(key) is not True:
                    LOGGER.warning(
                        "释放按键 %r 未真正生效（底层返回 False/None，可能被 UIPI 拦截）", key
                    )
            except Exception as exc:  # noqa: BLE001 - 释放路径尽力而为，失败必须记录
                LOGGER.warning("释放按键 %r 失败：%s", key, exc)
        self._pressed.clear()

    def stop(self) -> None:
        if self._stopped:
            return
        self._mark_stopped()
        # 注意：stop 是收尾路径，即使底层释放失败也只记录不抛出，
        # 否则会掩盖触发 stop 的原始异常（例如 kill switch 的原因）。
        self._release_all_physical()
