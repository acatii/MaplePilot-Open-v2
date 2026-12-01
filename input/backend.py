"""输入后端抽象：所有键鼠输入的唯一入口（硬约束 2）。

业务代码只能通过 InputBackend 的 press / release / move / click / stop
五个方法发起输入，不得直接依赖具体键鼠库（例如 pydirectinput）。

阶段 2 只定义接口与软件后端；HardwareIsolationBackend / VMIsolatedBackend
只保留接口位置，不实现（硬约束 6）。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

#: 允许点击的鼠标按键。
CLICK_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})

#: 后端默认支持的按键名（小写）。具体后端可覆写为更严格的子集。
DEFAULT_SUPPORTED_KEYS: frozenset[str] = frozenset(
    """
    left right up down space enter esc tab shift ctrl alt
    z x c v a s d f q w e r
    0 1 2 3 4 5 6 7 8 9
    f1 f2 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12
    home end pageup pagedown insert delete backspace
    """.split()
)


def _is_int(value: object) -> bool:
    """严格整数判定：bool 不是坐标（避免 True 被当成 1）。"""
    return isinstance(value, int) and not isinstance(value, bool)


class InputBackendError(RuntimeError):
    """输入后端错误的基类。"""


class InputOutOfBoundsError(InputBackendError):
    """目标坐标越界或坐标类型非法。"""


class InputKeyNotSupportedError(InputBackendError):
    """按键名不在后端支持列表内。"""


class InputBackendStoppedError(InputBackendError):
    """后端已 stop，拒绝任何后续输入（kill switch 触发后的状态）。"""


class InputBackendLockedError(InputBackendError):
    """后端已锁定，拒绝任何后续输入（F12 急停 / 失焦保护触发后的状态）。

    锁与 stop 的区别：锁是**可恢复**的暂停，必须人工确认后 unlock；
    stop 是终态，不可恢复。
    """


class InputInjectionError(InputBackendError):
    """底层注入失败：输入事件未真正进入系统输入流。

    典型成因是 Windows UIPI（用户界面特权隔离）：完整性级别较低的进程
    无法向较高完整性级别的窗口注入输入，SendInput 直接丢弃事件且不报错。
    实测环境：客户端进程为 High（S-1-16-12288），agent 为 Low（S-1-16-4096）。

    抛出本异常意味着"动作没有真正发生"，调用方必须当作失败处理，
    绝不能当作已执行。
    """


@dataclass(frozen=True, slots=True)
class ScreenBounds:
    """目标窗口的屏幕范围：坐标合法区间为 [0, width) x [0, height)。"""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"屏幕范围必须为正：width={self.width}, height={self.height}")

    def contains(self, x: int, y: int) -> bool:
        """坐标是否落在范围内。"""
        return 0 <= x < self.width and 0 <= y < self.height

    def validate(self, x: int, y: int) -> None:
        """越界即抛 InputOutOfBoundsError。"""
        if not _is_int(x) or not _is_int(y):
            raise InputOutOfBoundsError(f"坐标必须是整数：({x!r}, {y!r})")
        if not self.contains(x, y):
            raise InputOutOfBoundsError(
                f"坐标越界：({x}, {y}) 不在 [0,{self.width}) x [0,{self.height}) 内"
            )


class InputBackend(abc.ABC):
    """输入后端抽象基类。

    子类必须实现 press / release / move / click / stop；越界坐标、非法按键、
    stop 之后的输入一律显式抛错，不静默丢弃。
    """

    def __init__(
        self, bounds: ScreenBounds, *, supported_keys: frozenset[str] | None = None
    ) -> None:
        self._bounds = bounds
        self._supported_keys = DEFAULT_SUPPORTED_KEYS if supported_keys is None else supported_keys
        self._stopped = False
        #: 原子布尔标志：必须先置 True 再释放按键，防止「刚释放又被按下」。
        self._locked = False

    @property
    def bounds(self) -> ScreenBounds:
        """目标屏幕范围。"""
        return self._bounds

    @property
    def supported_keys(self) -> frozenset[str]:
        """后端支持的按键集合。"""
        return self._supported_keys

    @property
    def stopped(self) -> bool:
        """是否已停止（停止后拒绝所有输入）。"""
        return self._stopped

    @property
    def locked(self) -> bool:
        """是否已锁定（F12 急停 / 失焦保护生效中）。"""
        return self._locked

    def lock(self) -> None:
        """原子急停：先置 locked，再释放所有已按下的键。

        顺序不能反。若先 release 再 locked，两步之间进来的按键会被
        「刚释放完又按下」，急停失效。locked 用单字节布尔，不包锁对象，
        避免急停路径本身被死锁卡住。
        """
        self._locked = True
        self._release_all_physical()

    def unlock(self) -> None:
        """解除锁定。只能由人工确认后调用，绝不自动恢复。"""
        self._locked = False

    @abc.abstractmethod
    def press(self, key: str) -> None:
        """按下按键（不自动释放）。"""

    @abc.abstractmethod
    def release(self, key: str) -> None:
        """释放按键。"""

    @abc.abstractmethod
    def move(self, x: int, y: int) -> None:
        """把鼠标移动到目标坐标。"""

    @abc.abstractmethod
    def click(self, x: int, y: int, button: str = "left") -> None:
        """在目标坐标点击鼠标。"""

    @abc.abstractmethod
    def stop(self) -> None:
        """停止后端：释放已按下的按键，之后拒绝任何输入。"""

    def _assert_running(self) -> None:
        if self._stopped:
            raise InputBackendStoppedError("后端已 stop，拒绝继续输入（kill switch 生效中）")

    def _assert_unlocked(self) -> None:
        if self._locked:
            raise InputBackendLockedError("后端已锁定，拒绝继续输入（急停 / 失焦保护生效中）")

    def _release_all_physical(self) -> None:  # noqa: B027 - 可选钩子，无状态子类无需实现
        """释放所有已按下的物理键。

        基类不持有按键状态，默认无操作；有状态的子类必须覆写。
        ``lock()`` 先置 locked 再调用本方法，保证不会漏放按键。
        """

    def _mark_stopped(self) -> None:
        self._stopped = True

    def _check_key(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            raise InputKeyNotSupportedError(f"按键名非法：{key!r}")
        normalized = key.strip().lower()
        if normalized not in self._supported_keys:
            raise InputKeyNotSupportedError(f"按键 {key!r} 不在后端支持列表内")
        return normalized

    def _check_point(self, x: int, y: int) -> tuple[int, int]:
        self._bounds.validate(x, y)
        return x, y

    @staticmethod
    def _check_button(button: str) -> str:
        normalized = button.strip().lower() if isinstance(button, str) else ""
        if normalized not in CLICK_BUTTONS:
            raise InputKeyNotSupportedError(
                f"鼠标按键 {button!r} 不支持，允许：{sorted(CLICK_BUTTONS)}"
            )
        return normalized
