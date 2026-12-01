"""爬绳接入的前置验证：UP 键释放坑（老板指定必须先验证）。

背景
====

AI3 的 `maplestory-opencv-automation` `KeyBoardController.py:552`：

    def climb_up(self):
        self._key_down(self.up_key)      # 只按下，不松开

作者注释（:573）：「因为一直没办法弹起 UP，所以直接写在这里」——
它在 `_release_all` 里专门硬编码了一次 `_key_up(self.up_key)` 来兜底。

这说明**爬绳时 UP 键极易忘记释放**，是本项目接入 `RopeLatch` 时的高危点。

本文件的职责
============

在真正接入主循环**之前**，用 Mock 证明三件事：

1. `RopeLatch` 在"底部启动"（角色还没抓住绳子）时不会误判为在爬；
2. 一旦判定卡住（`stuck`），调用方能据此**主动释放 UP**；
3. 释放后状态干净，不会残留"以为还在爬"的错觉。
"""
from __future__ import annotations

from behavior.rope_climber import ClimbDirection, RopeLatch
from spatial.coordinate import Coordinate


def _pt(x: int, y: int) -> Coordinate:
    return Coordinate(x=x, y=y, system="map")


class FakeKeyState:
    """模拟按键状态管理器，记录 UP 键的按下与释放。"""

    def __init__(self) -> None:
        self.pressed: set[str] = set()
        self.history: list[tuple[str, str]] = []

    def sync(self, keys: set[str]) -> None:
        """把当前应按下集合同步过去（幂等）。"""
        to_press = keys - self.pressed
        to_release = self.pressed - keys
        for key in sorted(to_release):
            self.history.append(("release", key))
        for key in sorted(to_press):
            self.history.append(("press", key))
        self.pressed = set(keys)

    def release_all(self) -> None:
        self.sync(set())


def test_bottom_start_does_not_falsely_detect_climbing() -> None:
    """**底部启动**：角色站在绳底还没抓住时，不能误判为在爬绳。

    如果这里误判，上层就会立刻按住 UP 不放，而角色根本没在绳上——
    UP 键从此再也收不回来（正是 AI3 那个坑）。
    """
    latch = RopeLatch()
    keys = FakeKeyState()

    # 角色站在绳底，反复左右微调但**没有纵向移动**。
    for x in (100, 101, 100, 102, 100):
        latch.observe(_pt(x, 500), delta_seconds=0.05)
        if latch.on_rope:
            keys.sync({"up"})

    assert latch.on_rope is False, "底部微调不该被判定为在爬绳"
    assert keys.pressed == set(), "未确认抓绳前不得按住 UP"


def test_stuck_triggers_up_release() -> None:
    """**核心**：卡住时调用方能据此释放 UP，不留残留。"""
    latch = RopeLatch(stuck_timeout=0.5)
    keys = FakeKeyState()

    # 抓住绳子并按住 UP。
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 496))
    assert latch.on_rope is True
    keys.sync({"up"})
    assert keys.pressed == {"up"}

    # 之后一直不动 -> 判定卡住 -> 上层释放 UP。
    for _ in range(6):
        latch.observe(_pt(100, 496), delta_seconds=0.2)
    assert latch.stuck is True, "长时间无纵向移动应判定卡住"

    if latch.stuck:
        keys.release_all()
        latch.release(_pt(100, 496))

    assert keys.pressed == set(), "卡住后必须释放 UP，否则键会一直按着"
    assert ("release", "up") in keys.history
    assert latch.on_rope is False


def test_ground_state_never_holds_up() -> None:
    """在地面上无论多久都不该按住 UP。"""
    latch = RopeLatch(stuck_timeout=0.2)
    keys = FakeKeyState()

    latch.observe(_pt(100, 500))
    for _ in range(20):
        latch.observe(_pt(100, 500), delta_seconds=0.5)
        if latch.on_rope:
            keys.sync({"up"})

    assert keys.pressed == set(), "地面状态按住 UP 会把角色顶到绳上或卡住"


def test_climb_direction_drives_key_choice() -> None:
    """方向决定按 UP 还是 DOWN——不能一律按 UP。"""
    up_latch = RopeLatch()
    up_latch.observe(_pt(100, 500))
    up_latch.observe(_pt(100, 496))
    assert up_latch.direction is ClimbDirection.UP

    down_latch = RopeLatch()
    down_latch.observe(_pt(100, 500))
    down_latch.observe(_pt(100, 504))
    assert down_latch.direction is ClimbDirection.DOWN


def test_release_is_idempotent() -> None:
    """重复释放不报错、不产生多余按键。"""
    latch = RopeLatch()
    keys = FakeKeyState()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 496))
    keys.sync({"up"})

    latch.release(_pt(100, 496))
    keys.release_all()
    latch.release(_pt(100, 496))
    keys.release_all()

    assert keys.pressed == set()
    releases = [h for h in keys.history if h == ("release", "up")]
    assert len(releases) == 1, "幂等释放不该重复发 release"


def test_drop_detected_when_moving_sideways() -> None:
    """横向脱离绳子时状态要清空，避免"以为还在爬"继续按住 UP。"""
    latch = RopeLatch(enter_dx=3.0, exit_dx=5.0)
    keys = FakeKeyState()

    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 496))
    keys.sync({"up"})
    assert latch.on_rope is True

    latch.observe(_pt(130, 496))
    assert latch.on_rope is False
    # 上层逻辑：一旦不在绳上就释放。
    if not latch.on_rope:
        keys.release_all()
    assert keys.pressed == set()
