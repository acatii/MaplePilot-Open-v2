"""按键状态管理：意图-实际双状态 + 轴互斥 + 可查询快照（P0-2）。

为什么需要这一层
================

`InputBackend` 是**无状态**的：它只会 `press(key)` / `release(key)`，
不知道"现在有哪些键按着"，也不知道"按下左之前该先松开右"。
把这两件事交给调用方做，结果是每个调用点都要自己记状态——漏一次就卡键。

AI3 的教训（`ANALYSIS_INPUT_AI3.md`）
--------------------------------------
- `maplestory-opencv-automation` 的 `_release_all` 里有一行硬编码：
  `self._key_up(self.up_key)  # 因為一直沒辦法彈起UP，所以直接寫在這裡`。
  这是**卡键事故的化石**：作者没查根因，直接在释放路径打了补丁。
- `MapleStoryAutoLevelUp-CN` 的注释：`方向键会一直保持按下…等前台切回来
  角色已经在往一个方向暴走`。
- 6 个同类项目里**只有 1 家**做了超时看门狗，**只有 1 家**提供了状态查询接口。

本模块负责前两件事（记录状态、轴互斥），超时看门狗在 `safety/watchdog.py`。

三条设计原则
============

1. **幂等差量同步**（主接口 `sync`）
   调用方说"我想要这些键按着"，而不是"按这个/松那个"。
   `sync` 重复调用不会重复按键，调用方也永远不会算错该按还是该松。
   出处：MacroStory 的 `translate_key_state` + 另一项目的 `KeyExecutor.apply`。

2. **轴互斥**
   "左右互斥"抽象成"同一轴只允许一个键按下"。将来加上下轴、斜向组合，
   逻辑不用改。出处：maplebot-limkoaniun 的 `_held_x` / `_held_y` 槽位设计。

3. **查询返回不可变快照**
   `snapshot()` 返回 `KeyStateSnapshot`（frozen dataclass），不是内部集合的活引用。
   外部拿不到可变状态，就不可能绕过管理器直接改。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

from .backend import InputBackend, InputBackendError

LOGGER = logging.getLogger(__name__)

#: 复合键重叠默认值（毫秒）。与 `core.config` 的默认值保持一致。
#:
#: 复合键 = 跳 + 方向这类协同动作。前一个键还没松开，后一个就要按下，
#: 否则游戏收到的是"先停再跳"，跳跃会变成原地跳。
DEFAULT_OVERLAP_MS: Final[float] = 40.0

#: 反向键间隙默认值（毫秒）。
#:
#: 反向键 = 左切右这类互斥动作。中间必须留微间隙，否则会被判为同时按下。
DEFAULT_OPPOSITE_GAP_MS: Final[float] = 40.0

#: 时序参数的硬边界（毫秒）。越界报错而不是钳制。
HARD_OVERLAP_MS_RANGE: Final[tuple[float, float]] = (20.0, 80.0)
HARD_OPPOSITE_GAP_MS_RANGE: Final[tuple[float, float]] = (20.0, 70.0)


def _validate_ms(value: float, where: str) -> float:
    """校验毫秒参数是合法正数；越界由 `core.config` 在加载期把关。"""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise KeyStateError(f"{where} 必须是数字，实际：{value!r}")
    if value < 0:
        raise KeyStateError(f"{where} 不能为负，实际 {value}")
    return float(value)

#: 默认的轴分组：同一轴内最多一个键处于按下态。
#:
#: 键名是**语义名**（与 `config.input.keymap` 的左侧一致），不是物理键名。
#: 这样换键位时轴逻辑完全不用改。
DEFAULT_AXIS_GROUPS: Final[Mapping[str, tuple[str, ...]]] = {
    "horizontal": ("left", "right"),
    "vertical": ("up", "down"),
}

#: 方向语义名（用于识别"这个键属于哪个轴"）。
DIRECTION_KEYS: Final[frozenset[str]] = frozenset(
    {"left", "right", "up", "down"}
)


class KeyStateError(RuntimeError):
    """按键状态管理器使用方式非法。"""


@dataclass(frozen=True, slots=True)
class KeyStateSnapshot:
    """按键状态的不可变快照（供外部查询与审计）。

    返回快照而不是活引用，是为了让"查询"不可能变成"篡改"。
    """

    #: 当前处于按下态的**物理键名**（已按 keymap 翻译）。
    pressed: frozenset[str] = frozenset()
    #: 当前处于按下态的**语义名**（如 left / jump）。
    pressed_semantic: frozenset[str] = frozenset()
    #: 每个轴当前占据的语义键名（如 {"horizontal": "left"}）。
    axis_holders: Mapping[str, str] = field(default_factory=dict)
    #: 累计按下次数（用于审计与抖动检测）。
    total_presses: int = 0
    #: 累计释放次数。
    total_releases: int = 0
    #: 因轴互斥而自动释放的次数（诊断"频繁切向"用）。
    axis_conflicts: int = 0

    @property
    def empty(self) -> bool:
        """是否没有任何键处于按下态。"""
        return not self.pressed

    def is_pressed(self, semantic_or_key: str) -> bool:
        """某个语义名或物理键名当前是否按下。"""
        return semantic_or_key in self.pressed_semantic or semantic_or_key in self.pressed


class KeyStateManager:
    """按键状态管理器：记录按下了什么，并在切换方向时释放反向键。

    典型用法
    --------
    ```python
    manager = KeyStateManager(backend, keymap={"left": "left", "right": "right"})
    manager.sync(["left"])          # 按下左；若右正按着，先松右
    manager.sync(["left", "jump"])  # 左保持，额外按下跳
    manager.sync([])                # 全部松开
    manager.snapshot().pressed      # 查询当前按着什么
    ```

    线程安全
    --------
    **不保证线程安全**。本项目管理的是"逻辑状态"，与后端调用必须处在同一执行线程，
    否则"我查到的状态"和"后端实际状态"会不一致。需要跨线程时由调用方加锁。
    这是有意的取舍：加锁会掩盖"多线程同时按键"这个更根本的设计问题。
    """

    def __init__(
        self,
        backend: InputBackend,
        *,
        keymap: Mapping[str, str] | None = None,
        axis_groups: Mapping[str, tuple[str, ...]] | None = None,
        release_opposite_first: bool = True,
        overlap_ms: float = DEFAULT_OVERLAP_MS,
        opposite_gap_ms: float = DEFAULT_OPPOSITE_GAP_MS,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(backend, InputBackend):
            raise KeyStateError(
                f"backend 必须是 InputBackend，实际：{type(backend).__name__}"
            )
        self._backend = backend
        self._keymap: dict[str, str] = dict(keymap or {})
        source_axes = DEFAULT_AXIS_GROUPS if axis_groups is None else axis_groups
        self._axis_groups: dict[str, tuple[str, ...]] = {
            name: tuple(members) for name, members in source_axes.items()
        }
        self._release_opposite_first = bool(release_opposite_first)

        # 时序参数（秒）。配置层以毫秒给出，这里换算一次，内部统一用秒。
        self._overlap_s = _validate_ms(overlap_ms, "overlap_ms") / 1000.0
        self._opposite_gap_s = _validate_ms(opposite_gap_ms, "opposite_gap_ms") / 1000.0
        # sleep 可注入：测试里换成假实现，断言"等了多久"而不真的等。
        self._sleep: Callable[[float], None] = time.sleep if sleep is None else sleep
        # 累计等待时长（秒），供审计与测试断言。
        self._total_wait_s = 0.0

        # 语义名 -> 物理键名（已按下）的反向索引
        self._pressed: dict[str, str] = {}
        self._total_presses = 0
        self._total_releases = 0
        self._axis_conflicts = 0

    # ------------------------------------------------------------ 查询接口

    @property
    def backend(self) -> InputBackend:
        """受本管理器管辖的后端。"""
        return self._backend

    @property
    def release_opposite_first(self) -> bool:
        """切换方向时是否先释放反向键。"""
        return self._release_opposite_first

    @property
    def overlap_seconds(self) -> float:
        """复合键重叠时长（秒）。"""
        return self._overlap_s

    @property
    def opposite_gap_seconds(self) -> float:
        """反向键间隙时长（秒）。"""
        return self._opposite_gap_s

    @property
    def total_wait_seconds(self) -> float:
        """累计等待时长（秒）。审计用：能看出时序参数有没有把节奏拖慢。"""
        return self._total_wait_s

    def snapshot(self) -> KeyStateSnapshot:
        """返回当前状态的不可变快照。"""
        holders: dict[str, str] = {}
        for axis, members in self._axis_groups.items():
            for member in members:
                if member in self._pressed:
                    holders[axis] = member
                    break
        return KeyStateSnapshot(
            pressed=frozenset(self._pressed.values()),
            pressed_semantic=frozenset(self._pressed),
            axis_holders=holders,
            total_presses=self._total_presses,
            total_releases=self._total_releases,
            axis_conflicts=self._axis_conflicts,
        )

    def is_pressed(self, semantic: str) -> bool:
        """某个语义键当前是否按下。"""
        return semantic in self._pressed

    def pressed_semantic(self) -> frozenset[str]:
        """当前按下的语义键集合。"""
        return frozenset(self._pressed)

    def resolve_key(self, semantic: str) -> str:
        """把语义名翻译成物理键名；未配置时原样返回（视为物理键名）。"""
        return self._keymap.get(semantic, semantic)

    def axis_of(self, semantic: str) -> str | None:
        """某个语义键属于哪个轴；不属于任何轴时返回 None。"""
        for axis, members in self._axis_groups.items():
            if semantic in members:
                return axis
        return None

    # ------------------------------------------------------------ 主接口

    def sync(self, want: Iterable[str]) -> KeyStateSnapshot:
        """把按键状态同步到"期望集合"（幂等）。

        参数
        ----
        want:
            期望处于按下态的**语义键名**集合。不在其中的键会被释放。

        返回
        ----
        同步完成后的状态快照。

        为什么是幂等的
        --------------
        `sync(["left"])` 调用一次和调用一百次，结果都是"只有左键按下"。
        调用方不需要知道自己上次按了什么，也就不会算错。
        """
        desired = self._normalize(want)

        # 1) 先处理轴冲突：同一轴里若有两个键都在期望集合中，保留一个、拒绝另一个。
        desired = self._resolve_axis_conflicts(desired)

        to_release = sorted(set(self._pressed) - desired)
        to_press = sorted(desired - set(self._pressed))

        # 2) 把"要释放的"与"要按下的"分成两类：
        #    - 同轴反向（左<->右）：互斥，中间必须留间隙，否则游戏判为同时按下；
        #    - 非同轴（跳 + 方向）：协同，后按的要在前者松开之前按下，否则动作断成两截。
        opposite_pairs, cooperative = self._classify(to_release, to_press)

        # 3) 协同键：**先按下新键**，让它们与旧键重叠。
        #    重叠时长在释放旧键之前等待——这就是"前一个键还没松开，后一个已经按下"。
        pressed_cooperative = False
        for semantic in cooperative:
            self._press(semantic)
            to_press.remove(semantic)
            pressed_cooperative = True

        # 4) 反向键：先释放，留出间隙，再按下新方向。
        if opposite_pairs:
            for old, new in opposite_pairs:
                self._release(old)
                to_release.remove(old)
                self._wait(self._opposite_gap_s)
                self._press(new)
                to_press.remove(new)
        elif self._release_opposite_first and to_release and to_press:
            # 剩下的既不同轴、又不同时出现时，仍保持"先释放后按下"的保守顺序。
            for semantic in to_release:
                self._release(semantic)
            to_release = []

        # 5) 收尾：先让协同键与旧键重叠一段时间，再释放旧键，最后按下剩余新键。
        if pressed_cooperative and to_release:
            self._wait(self._overlap_s)
        for semantic in to_release:
            self._release(semantic)
        for semantic in to_press:
            self._press(semantic)

        return self.snapshot()

    def _classify(
        self, to_release: list[str], to_press: list[str]
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """把待变动的键分成"反向对"与"协同键"。

        反向对：一松一按处在同一条轴上（例如松 right、按 left）。
        协同键：新按下的键，其所属轴**没有**任何旧键要释放
                （例如按下 jump 时只松 right——jump 不在 right 那条轴上）。

        返回 (反向对列表, 协同键列表)。反向对里每个旧键只配一个新键。
        """
        opposite_pairs: list[tuple[str, str]] = []
        remaining_release = list(to_release)
        remaining_press = list(to_press)

        for old in list(remaining_release):
            axis = self.axis_of(old)
            if axis is None:
                continue
            for new in list(remaining_press):
                if self.axis_of(new) != axis:
                    continue
                opposite_pairs.append((old, new))
                remaining_release.remove(old)
                remaining_press.remove(new)
                break

        # 协同键：按下它们不会导致任何"同轴旧键"被释放（那属于反向切换）。
        cooperative = [
            key
            for key in remaining_press
            if not any(
                self.axis_of(old) is not None and self.axis_of(old) == self.axis_of(key)
                for old in remaining_release
            )
        ]
        return opposite_pairs, cooperative

    def _wait(self, seconds: float) -> None:
        """按需等待，并累计时长。零或负值直接跳过（不为 0ms 调用 sleep）。"""
        if seconds <= 0:
            return
        self._sleep(seconds)
        self._total_wait_s += seconds

    def press(self, semantic: str) -> KeyStateSnapshot:
        """按下一个语义键（若其轴已被占，先释放占位键）。

        这是 `sync` 的语法糖，语义等价于 `sync(当前集合 | {semantic})`。
        """
        return self.sync(set(self._pressed) | {semantic})

    def release(self, semantic: str) -> KeyStateSnapshot:
        """释放一个语义键；未按下时是空操作（幂等）。"""
        return self.sync(set(self._pressed) - {semantic})

    def release_all(self, *, reason: str = "") -> KeyStateSnapshot:
        """释放全部按键。停止路径必须调用（兜底）。

        `reason` 只用于日志：卡键排查时"是谁释放的"和"释放了什么"同样重要。
        """
        if self._pressed:
            LOGGER.info(
                "释放全部按键：%s（原因：%s）",
                sorted(self._pressed),
                reason or "未说明",
            )
        return self.sync([])

    # ------------------------------------------------------------ 内部实现

    def _normalize(self, want: Iterable[str]) -> set[str]:
        """校验并规范化期望集合。"""
        if isinstance(want, str):
            # 传入单个字符串是最常见的误用：sync("left") 会被当成四个键 l/e/f/t。
            raise KeyStateError(
                f"sync() 需要键名集合，不能传单个字符串 {want!r}；"
                f"要按一个键请写 sync([{want!r}])"
            )
        result: set[str] = set()
        for item in want:
            if not isinstance(item, str) or not item.strip():
                raise KeyStateError(f"按键名必须是非空字符串，实际：{item!r}")
            result.add(item.strip().lower())
        return result

    def _resolve_axis_conflicts(self, desired: set[str]) -> set[str]:
        """同一轴里若有多个期望键，保留一个，其余丢弃并计数。

        为什么不是报错：调用方同时想要"左"和"右"通常是**决策抖动**的产物，
        报错会让整个循环崩掉；这里选择"保留排序靠前的那个 + 记录冲突次数"，
        让循环继续跑，同时把抖动暴露在 `snapshot().axis_conflicts` 里。
        """
        resolved = set(desired)
        for axis, members in self._axis_groups.items():
            wanted_here = sorted(m for m in members if m in resolved)
            if len(wanted_here) <= 1:
                continue
            keeper = wanted_here[0]
            for extra in wanted_here[1:]:
                resolved.discard(extra)
                self._axis_conflicts += 1
                LOGGER.warning(
                    "轴 %r 冲突：同时期望 %s，保留 %r、丢弃 %r（决策抖动？）",
                    axis,
                    wanted_here,
                    keeper,
                    extra,
                )
        return resolved

    def _press(self, semantic: str) -> None:
        """按下单个语义键（内部）。"""
        key = self.resolve_key(semantic)
        self._backend.press(key)
        self._pressed[semantic] = key
        self._total_presses += 1

    def _release(self, semantic: str) -> None:
        """释放单个语义键（内部）。释放失败也把状态清掉，避免状态永久卡住。"""
        key = self._pressed.pop(semantic, None)
        if key is None:
            return
        try:
            self._backend.release(key)
        except InputBackendError as exc:
            # 释放失败时**仍然**从状态里移除：状态若留着，下次 sync 会以为
            # 这个键还按着，从而跳过释放——那才是真正的永久卡键。
            # 后端已 stop 是这条路径最常见的成因（kill switch 触发）。
            LOGGER.warning("释放按键 %r（语义 %r）失败：%s", key, semantic, exc)
        finally:
            self._total_releases += 1
