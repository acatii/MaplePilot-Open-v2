"""爬绳锁存测试：证明滞回能消除"抓住又掉下来"的反复抖动。

核心验证
========

爬绳状态机的价值不在于"能抓住"，而在于**抓住之后不轻易丢**。
所以测试重点是：

1. 滞回：进入阈值与退出阈值不对称，临界点上不抖动；
2. 卡住检测：长时间没动要能识别；
3. 方向记录：上行/下行不来回翻转。
"""
from __future__ import annotations

import pytest

from behavior.rope_climber import (
    DEFAULT_ENTER_DX,
    DEFAULT_EXIT_DX,
    ClimbDirection,
    RopeError,
    RopeLatch,
)
from spatial.coordinate import Coordinate


def _pt(x: int, y: int) -> Coordinate:
    return Coordinate(x=x, y=y, system="map")


def test_first_observation_only_establishes_anchor() -> None:
    """第一帧只建基准，不判定状态（没有基准就没有 dx/dy）。"""
    latch = RopeLatch()
    changed = latch.observe(_pt(100, 500))
    assert changed is False
    assert latch.on_rope is False


def test_grabs_when_aligned_and_moving_vertically() -> None:
    """横向贴住 + 纵向移动 = 抓住绳子。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))  # 上移 3px
    assert latch.on_rope is True
    assert latch.direction is ClimbDirection.UP


def test_does_not_grab_without_vertical_motion() -> None:
    """只在绳子旁边站着不动，不该判定为在爬绳。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 500))
    assert latch.on_rope is False, "原地不动不能算抓住"


def test_does_not_grab_when_horizontally_far() -> None:
    """横向离得远，即使纵向有变化也不算抓住。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(200, 497))
    assert latch.on_rope is False


# ---------------------------------------------------------------- 滞回（核心）


def test_hysteresis_keeps_state_at_boundary() -> None:
    """**核心**：在进入/退出阈值之间时，已抓住的状态必须保持。

    这正是"反复失锁"的解药：横向抖 4px（介于 3 和 5 之间）时，
    新抓的会判定"还不够近"，但已抓住的**不会**掉。
    """
    latch = RopeLatch(enter_dx=3.0, exit_dx=5.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.on_rope is True

    # 横向偏出 4px：超过进入阈值(3)，但未超过退出阈值(5)。
    latch.observe(_pt(104, 497))
    assert latch.on_rope is True, "4px 抖动不该丢锁——这就是滞回的意义"


def test_drops_when_beyond_exit_threshold() -> None:
    """横向超出退出阈值才真正脱离。"""
    latch = RopeLatch(enter_dx=3.0, exit_dx=5.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    latch.observe(_pt(110, 497))
    assert latch.on_rope is False


def test_no_flapping_on_repeated_boundary_jitter() -> None:
    """**核心**：在临界点反复抖动，状态不能反复翻转。"""
    latch = RopeLatch(enter_dx=3.0, exit_dx=5.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.on_rope is True

    changes = 0
    for dx in (2, 4, 2, 4, 2, 4):
        if latch.observe(_pt(100 + dx, 497)):
            changes += 1
    assert changes == 0, f"临界抖动导致 {changes} 次状态翻转，说明滞回没生效"
    assert latch.on_rope is True


def test_rejects_inverted_thresholds() -> None:
    """退出阈值小于进入阈值会让状态疯狂抖动，必须构造即报错。"""
    with pytest.raises(RopeError):
        RopeLatch(enter_dx=5.0, exit_dx=3.0)


# ---------------------------------------------------------------- 方向


def test_direction_up_and_down() -> None:
    """上下行方向要记录正确。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.direction is ClimbDirection.UP

    latch2 = RopeLatch()
    latch2.observe(_pt(100, 500))
    latch2.observe(_pt(100, 503))
    assert latch2.direction is ClimbDirection.DOWN


def test_direction_updates_while_climbing() -> None:
    """在绳上反向爬时方向要跟着更新。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.direction is ClimbDirection.UP
    latch.observe(_pt(100, 500))
    assert latch.direction is ClimbDirection.DOWN


def test_direction_is_none_on_ground() -> None:
    """在地面时方向为 NONE。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 500))
    assert latch.direction is ClimbDirection.NONE


# ---------------------------------------------------------------- 卡住检测


def test_stuck_detected_after_timeout() -> None:
    """在绳上长时间不动 = 卡住。"""
    latch = RopeLatch(stuck_timeout=1.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.on_rope is True
    assert latch.stuck is False

    latch.observe(_pt(100, 497), delta_seconds=0.6)
    latch.observe(_pt(100, 497), delta_seconds=0.6)
    assert latch.stuck is True, "超过 stuck_timeout 没动应判定卡住"


def test_movement_resets_stuck_timer() -> None:
    """一有移动就重置卡住计时。"""
    latch = RopeLatch(stuck_timeout=1.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    latch.observe(_pt(100, 497), delta_seconds=0.8)
    latch.observe(_pt(100, 495), delta_seconds=0.1)  # 动了
    assert latch.stuck is False


def test_stuck_is_false_on_ground() -> None:
    """在地面待多久都不算"卡在绳上"。"""
    latch = RopeLatch(stuck_timeout=0.1)
    latch.observe(_pt(100, 500))
    for _ in range(10):
        latch.observe(_pt(100, 500), delta_seconds=1.0)
    assert latch.stuck is False


# ---------------------------------------------------------------- 主动控制


def test_should_grab_when_intent_set() -> None:
    """设了方向但还没抓住时，应提示"该去抓绳"。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.set_direction(ClimbDirection.UP)
    assert latch.should_grab is True


def test_should_grab_false_when_already_on_rope() -> None:
    """已经抓住了就不该再去抓。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.set_direction(ClimbDirection.UP)
    latch.observe(_pt(100, 497))
    assert latch.on_rope is True
    assert latch.should_grab is False


def test_release_clears_state() -> None:
    """主动释放后状态清空。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    latch.release(_pt(100, 497))
    assert latch.on_rope is False
    assert latch.direction is ClimbDirection.NONE


def test_reset_clears_anchor() -> None:
    """重置后连基准都清空，需要重新建立。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    latch.reset()
    assert latch.on_rope is False
    # 重置后第一帧又只建基准，不会立刻判定抓住。
    latch.observe(_pt(100, 400))
    assert latch.on_rope is False


# ---------------------------------------------------------------- 计数与诊断


def test_counts_grabs_and_drops() -> None:
    """抓取/脱离次数要能统计（诊断"是不是在反复抓"）。"""
    latch = RopeLatch(enter_dx=3.0, exit_dx=5.0)
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    assert latch.state().grabs == 1
    latch.observe(_pt(120, 497))
    assert latch.state().drops == 1


def test_state_describe_is_readable() -> None:
    """状态描述要能直接看懂。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    latch.observe(_pt(100, 497))
    text = latch.state().describe()
    assert "绳上" in text
    assert "up" in text


# ---------------------------------------------------------------- 校验


def test_rejects_non_coordinate() -> None:
    """非 Coordinate 必须报错（硬约束 3）。"""
    latch = RopeLatch()
    with pytest.raises(RopeError):
        latch.observe((1, 2))  # type: ignore[arg-type]


def test_rejects_viewport_coordinate() -> None:
    """视口坐标不能用于地图定位（硬约束 3）。"""
    latch = RopeLatch()
    with pytest.raises(RopeError):
        latch.observe(Coordinate(x=1, y=2, system="viewport"))


def test_rejects_negative_delta() -> None:
    """时间不能倒流。"""
    latch = RopeLatch()
    latch.observe(_pt(100, 500))
    with pytest.raises(RopeError):
        latch.observe(_pt(100, 500), delta_seconds=-1.0)


def test_rejects_bad_direction() -> None:
    """set_direction 只接受枚举值。"""
    latch = RopeLatch()
    with pytest.raises(RopeError):
        latch.set_direction("up")  # type: ignore[arg-type]


def test_default_thresholds_are_sane() -> None:
    """默认阈值必须满足滞回关系。"""
    assert DEFAULT_EXIT_DX >= DEFAULT_ENTER_DX
