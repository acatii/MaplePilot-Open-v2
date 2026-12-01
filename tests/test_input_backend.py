"""阶段 2：input 后端单元测试。

覆盖验收要求：
- factory 按配置返回 software 后端；
- software 后端的 press / release / move / click / stop 全部经 InputBackend；
- 越界坐标、非法按键、未知鼠标键一律被拒（显式抛错，不静默丢弃）。
"""

from __future__ import annotations

import logging

import pytest

from input.backend import (
    InputBackend,
    InputBackendStoppedError,
    InputInjectionError,
    InputKeyNotSupportedError,
    InputOutOfBoundsError,
    ScreenBounds,
)
from input.factory import (
    BACKEND_HARDWARE_ISOLATION,
    BACKEND_SOFTWARE,
    BACKEND_VM_ISOLATED,
    BackendConfig,
    create_backend,
)
from input.software import SoftwareInputBackend


class FakeDirectInput:
    """记录调用序列的 pydirectinput 假模块（测试注入用）。

    默认模拟注入成功（返回 True）；key_result 可改为 False / None，
    复现 SendInput 被 UIPI 拦截或按键名不在映射表时的静默失败。
    """

    PAUSE = 0.1
    FAILSAFE = True

    def __init__(self, key_result: object = True) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.key_result = key_result

    def keyDown(self, key):  # noqa: N802 - 与被替换的库 API 同名
        self.calls.append(("keyDown", (key,), {}))
        return self.key_result

    def keyUp(self, key):  # noqa: N802
        self.calls.append(("keyUp", (key,), {}))
        return self.key_result

    def moveTo(self, x, y, **kwargs):  # noqa: N802
        self.calls.append(("moveTo", (x, y), kwargs))

    def click(self, x=None, y=None, button="left", **kwargs):
        self.calls.append(("click", (x, y, button), kwargs))


@pytest.fixture()
def fake_pdi() -> FakeDirectInput:
    return FakeDirectInput()


@pytest.fixture()
def backend(fake_pdi: FakeDirectInput) -> SoftwareInputBackend:
    return SoftwareInputBackend(ScreenBounds(1920, 1080), module=fake_pdi)


def test_factory_returns_software_by_default(fake_pdi: FakeDirectInput) -> None:
    """MVP 默认（也是唯一）后端是 software。"""
    created = create_backend(BackendConfig(), pydirectinput_module=fake_pdi)
    assert isinstance(created, SoftwareInputBackend)
    assert isinstance(created, InputBackend)
    assert BackendConfig().kind == BACKEND_SOFTWARE


@pytest.mark.parametrize("kind", [BACKEND_HARDWARE_ISOLATION, BACKEND_VM_ISOLATED])
def test_factory_rejects_reserved_backends(kind: str, fake_pdi: FakeDirectInput) -> None:
    """硬件隔离 / 虚拟机后端在 MVP 只留接口，请求即 NotImplementedError（硬约束 6）。"""
    with pytest.raises(NotImplementedError):
        create_backend(BackendConfig(kind=kind), pydirectinput_module=fake_pdi)


def test_factory_rejects_unknown_backend(fake_pdi: FakeDirectInput) -> None:
    with pytest.raises(NotImplementedError):
        create_backend(BackendConfig(kind="totally-unknown"), pydirectinput_module=fake_pdi)


def test_injection_error_is_exported_and_subclasses_backend_error() -> None:
    """InputInjectionError 必须是公开接口，且继承 InputBackendError（便于统一捕获）。"""
    import input as input_package

    assert "InputInjectionError" in input_package.__all__
    assert issubclass(input_package.InputInjectionError, input_package.InputBackendError)


def test_backend_is_abstract() -> None:
    """InputBackend 是抽象基类，不允许直接实例化。"""
    with pytest.raises(TypeError):
        InputBackend(ScreenBounds(100, 100))  # type: ignore[abstract]


def test_press_and_release_go_through_backend(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    backend.press("Space")
    backend.release("space")
    assert [call[0] for call in fake_pdi.calls] == ["keyDown", "keyUp"]
    assert fake_pdi.calls[0][1] == ("space",)


def test_move_goes_through_backend(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    backend.move(640, 360)
    name, args, kwargs = fake_pdi.calls[-1]
    assert name == "moveTo"
    assert args == (640, 360)
    # pydirectinput 的固定 0.1s 暂停必须关闭，节奏交由 behavior 层控制
    assert kwargs.get("_pause") is False


def test_click_goes_through_backend(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    backend.click(100, 200, "right")
    name, args, kwargs = fake_pdi.calls[-1]
    assert name == "click"
    assert args == (100, 200, "right")
    assert kwargs.get("_pause") is False


def test_out_of_bounds_move_rejected(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    """越界坐标必须被拒，且不得触达底层库。"""
    for x, y in ((1920, 100), (100, 1080), (-1, 0), (0, -1)):
        with pytest.raises(InputOutOfBoundsError):
            backend.move(x, y)
    assert fake_pdi.calls == []


def test_out_of_bounds_click_rejected(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    with pytest.raises(InputOutOfBoundsError):
        backend.click(5000, 5000)
    assert fake_pdi.calls == []


def test_non_integer_coordinates_rejected(backend: SoftwareInputBackend) -> None:
    with pytest.raises(InputOutOfBoundsError):
        backend.move(12.5, 30)  # type: ignore[arg-type]
    with pytest.raises(InputOutOfBoundsError):
        backend.move(True, 30)  # type: ignore[arg-type]


def test_unknown_key_rejected(backend: SoftwareInputBackend, fake_pdi: FakeDirectInput) -> None:
    with pytest.raises(InputKeyNotSupportedError):
        backend.press("not-a-key")
    with pytest.raises(InputKeyNotSupportedError):
        backend.press("")
    assert fake_pdi.calls == []


def test_unknown_button_rejected(backend: SoftwareInputBackend, fake_pdi: FakeDirectInput) -> None:
    with pytest.raises(InputKeyNotSupportedError):
        backend.click(10, 10, "trackpad")
    assert fake_pdi.calls == []


@pytest.mark.parametrize("key_result", [False, None])
def test_press_raises_when_injection_fails(key_result: object) -> None:
    """底层注入失败必须抛 InputInjectionError，绝不静默吞掉。

    False = SendInput 未注入全部事件（UIPI 拦截的典型表现）；
    None = 按键名不在 KEYBOARD_MAPPING 内，库提前 return。
    """
    pdi = FakeDirectInput(key_result=key_result)
    backend = SoftwareInputBackend(ScreenBounds(1920, 1080), module=pdi)
    with pytest.raises(InputInjectionError):
        backend.press("a")
    # 失败不得把按键记为已按下，否则 stop 会做无意义的释放
    assert backend.pressed_keys == frozenset()


@pytest.mark.parametrize("key_result", [False, None])
def test_release_raises_when_injection_fails(key_result: object) -> None:
    pdi = FakeDirectInput(key_result=key_result)
    backend = SoftwareInputBackend(ScreenBounds(1920, 1080), module=pdi)
    with pytest.raises(InputInjectionError):
        backend.release("a")


def test_press_does_not_record_key_when_injection_fails() -> None:
    """注入失败后 backend 状态不得被污染：仍可 stop 且不残留按键。"""
    pdi = FakeDirectInput(key_result=False)
    backend = SoftwareInputBackend(ScreenBounds(1920, 1080), module=pdi)
    with pytest.raises(InputInjectionError):
        backend.press("a")
    backend.stop()
    assert backend.stopped is True
    assert backend.pressed_keys == frozenset()
    # stop 不应为未按下的键发 keyUp
    assert [call for call in pdi.calls if call[0] == "keyUp"] == []


def test_stop_logs_warning_when_release_fails(caplog: pytest.LogCaptureFixture) -> None:
    """stop 是收尾路径：释放失败只记 WARNING，不抛异常。"""
    pdi = FakeDirectInput(key_result=True)
    backend = SoftwareInputBackend(ScreenBounds(1920, 1080), module=pdi)
    backend.press("a")
    pdi.key_result = False  # 之后底层开始失败
    with caplog.at_level(logging.WARNING, logger="input.software"):
        backend.stop()
    assert any("未真正生效" in record.message for record in caplog.records)


def test_stop_releases_pressed_keys_and_blocks_further_input(
    backend: SoftwareInputBackend, fake_pdi: FakeDirectInput
) -> None:
    """kill switch 语义：stop 后释放已按下的键，并拒绝所有后续输入。"""
    backend.press("a")
    backend.press("d")
    backend.stop()
    assert [call for call in fake_pdi.calls if call[0] == "keyUp"] == [
        ("keyUp", ("a",), {}),
        ("keyUp", ("d",), {}),
    ]
    assert backend.stopped is True
    blocked_calls = (
        lambda: backend.press("a"),
        lambda: backend.move(1, 1),
        lambda: backend.click(1, 1),
    )
    for call in blocked_calls:
        with pytest.raises(InputBackendStoppedError):
            call()
    backend.stop()  # 重复 stop 幂等
