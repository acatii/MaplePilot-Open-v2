"""分场景离散档位学习器（SceneTuner）。

为什么用离散档位
================
连续浮点微调容易「学飘」：每次只动一点点，最后偏到危险区间还说不清在哪个值。
离散档位可枚举、可回滚、可审计，出问题能明确说「现在在 0.95 倍档」。

选档规则（任务书指定）
======================
- 档位：``[0.85B, 0.95B, 1.0B, 1.05B, 1.15B]``，B 为人工基准。
- 每档维护 ``{score, fail_streak, cooldown_until}``。
- 90% 选未冷却档位里 score 最高者；同分默认 1.0B。
- 10% 随机试探相邻档位。
- 仅干净样本参与更新：``score = 0.7 * score + 0.3 * reward``。
- 连续失败 3 次 → 冷却 300 秒、连败清零、切回 1.0B。
- **1.0B 免疫**：永远不进入冷却池，任何情况下都保底可用。

随机性统一走 ``behavior.RandomSource``（硬约束 4），不直接用 random。
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from behavior import RandomSource

LOGGER = logging.getLogger(__name__)

#: 持久化状态文件格式版本。
STATE_VERSION: int = 1

#: 人工基准档位。
BASE_FACTOR: float = 1.0

#: 默认五档（乘法系数）。
DEFAULT_TIERS: tuple[float, ...] = (0.85, 0.95, 1.0, 1.05, 1.15)

#: 连败熔断阈值与冷却时长。
FAIL_THRESHOLD: int = 3
COOLDOWN_SECONDS: float = 300.0

#: score 的 EMA 系数。
SCORE_ALPHA: float = 0.3

#: 试探相邻档位的概率。
EXPLORE_PROBABILITY: float = 0.1


@dataclass(slots=True)
class TierState:
    """单个档位的可学习状态。"""

    score: float = 0.0
    fail_streak: int = 0
    cooldown_until: float = 0.0


class SceneTuner:
    """一个场景（刹车 / 绳索 / 跨平台 / 索敌）对应一个 SceneTuner 实例。"""

    def __init__(
        self,
        *,
        rng: RandomSource | None = None,
        tiers: tuple[float, ...] = DEFAULT_TIERS,
        base_factor: float = BASE_FACTOR,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        fail_threshold: int = FAIL_THRESHOLD,
        explore_probability: float = EXPLORE_PROBABILITY,
        state_path: str | Path | None = None,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if not tiers:
            raise ValueError("档位列表不能为空")
        if base_factor not in tiers:
            raise ValueError(f"基准档 {base_factor} 必须在档位列表里：{tiers}")
        if cooldown_seconds <= 0:
            raise ValueError(f"冷却时长必须为正：{cooldown_seconds}")
        if fail_threshold <= 0:
            raise ValueError(f"熔断阈值必须为正：{fail_threshold}")
        if not 0.0 <= explore_probability <= 1.0:
            raise ValueError(f"试探概率必须落在 [0, 1]：{explore_probability}")

        self._tiers = tuple(sorted(tiers))
        self._base = base_factor
        self._cooldown = cooldown_seconds
        self._fail_threshold = fail_threshold
        self._explore_probability = explore_probability
        # 默认随机源本身就是开启状态（拟人化默认开启，不留跳过开关）。
        self._rng = rng if rng is not None else RandomSource()
        self._states = {factor: TierState() for factor in self._tiers}
        self._current = base_factor
        # 熔断冷却必须落盘：重启进程不能绕过 5 分钟冷却。
        self._state_path = None if state_path is None else Path(state_path)
        self._wall_clock = wall_clock
        # 载入时无法知道调用方的时钟原点（单调钟重启会归零），
        # 因此先记「剩余秒数」，等第一次 is_available(now=...) 再换算。
        self._pending_cooldown: dict[float, float] = {}
        self._load_state()

    @property
    def tiers(self) -> tuple[float, ...]:
        """全部档位（升序）。"""
        return self._tiers

    @property
    def base_factor(self) -> float:
        """人工基准档位。"""
        return self._base

    @property
    def current(self) -> float:
        """当前选中的档位。"""
        return self._current

    def state(self, factor: float) -> TierState:
        """返回档位状态；未知档位显式报错，避免静默写进错误档。"""
        try:
            return self._states[factor]
        except KeyError as exc:
            raise ValueError(f"未知档位 {factor}，合法档位：{self._tiers}") from exc

    @property
    def state_path(self) -> Path | None:
        """熔断状态持久化路径；None 表示仅内存。"""
        return self._state_path

    def is_available(self, factor: float, *, now: float) -> bool:
        """该档位当前是否可用（1.0B 永远可用）。"""
        if factor == self._base:
            return True
        self._consume_pending(factor, now)
        return self.state(factor).cooldown_until <= now

    def available_tiers(self, *, now: float) -> list[float]:
        """未冷却档位列表（至少包含 1.0B）。"""
        return [factor for factor in self._tiers if self.is_available(factor, now=now)]

    def select(self, *, now: float) -> float:
        """选择下一档：90% 利用，10% 试探相邻档位。"""
        available = self.available_tiers(now=now)
        if self._rng.chance(self._explore_probability):
            chosen = self._explore(available)
        else:
            chosen = self._exploit(available)
        self._current = chosen
        return chosen

    def update(self, reward: float, *, factor: float | None = None, clean: bool = True) -> None:
        """用干净样本更新 score；脏样本直接丢弃。"""
        if not clean:
            return
        target = self._current if factor is None else factor
        state = self.state(target)
        state.score = (1.0 - SCORE_ALPHA) * state.score + SCORE_ALPHA * reward

    def record_failure(self, *, factor: float | None = None, now: float) -> bool:
        """记录一次失败；达到阈值触发熔断并切回 1.0B。返回是否熔断。"""
        target = self._current if factor is None else factor
        state = self.state(target)
        if target == self._base:
            # 1.0B 免疫：人工基准永远不冷却，也不累计连败。
            state.fail_streak = 0
            return False
        state.fail_streak += 1
        if state.fail_streak < self._fail_threshold:
            self._save_state(now=now)
            return False
        state.cooldown_until = now + self._cooldown
        state.fail_streak = 0
        self._current = self._base
        # 熔断立刻落盘：即使进程随后被杀，重启后冷却仍然有效。
        self._save_state(now=now)
        LOGGER.warning(
            "档位 %s 连续失败 %d 次，冷却至 %.1fs，切回基准档",
            target,
            self._fail_threshold,
            state.cooldown_until,
        )
        return True

    # ── 熔断状态持久化 ────────────────────────────────────────

    def _consume_pending(self, factor: float, now: float) -> None:
        """把「载入时记下的剩余秒数」换算成当前时钟域的到期时刻。"""
        remaining = self._pending_cooldown.pop(factor, None)
        if remaining is None:
            return
        self.state(factor).cooldown_until = now + max(0.0, float(remaining))

    def _load_state(self) -> None:
        path = self._state_path
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOGGER.warning("读取档位熔断状态失败，按无冷却启动：%s", exc)
            return
        if not isinstance(raw, dict) or raw.get("version") != STATE_VERSION:
            LOGGER.warning("档位熔断状态版本不匹配，忽略：%s", path)
            return
        try:
            saved_at = float(raw.get("saved_at_wall", self._wall_clock()))
        except (TypeError, ValueError):
            saved_at = self._wall_clock()
        elapsed = max(0.0, self._wall_clock() - saved_at)
        tiers = raw.get("tiers", {})
        if not isinstance(tiers, dict):
            return
        for key, payload in tiers.items():
            try:
                factor = float(key)
            except (TypeError, ValueError):
                continue
            if factor not in self._states or not isinstance(payload, dict):
                continue
            state = self._states[factor]
            state.score = float(payload.get("score", 0.0))
            state.fail_streak = int(payload.get("fail_streak", 0))
            remaining = float(payload.get("cooldown_remaining", 0.0)) - elapsed
            if remaining > 0.0 and factor != self._base:
                self._pending_cooldown[factor] = remaining
        current = raw.get("current")
        if isinstance(current, (int, float)) and float(current) in self._states:
            self._current = float(current)
        if self._pending_cooldown:
            LOGGER.info("已恢复档位熔断状态：%d 个档位处于冷却", len(self._pending_cooldown))

    def _save_state(self, *, now: float) -> None:
        path = self._state_path
        if path is None:
            return
        tiers: dict[str, dict[str, float | int]] = {}
        for factor, state in self._states.items():
            remaining = self._pending_cooldown.get(factor)
            if remaining is None:
                remaining = max(0.0, state.cooldown_until - now)
            tiers[str(factor)] = {
                "score": state.score,
                "fail_streak": state.fail_streak,
                "cooldown_remaining": float(remaining),
            }
        payload = {
            "version": STATE_VERSION,
            "saved_at_wall": self._wall_clock(),
            "current": self._current,
            "tiers": tiers,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, path)
        except OSError as exc:
            LOGGER.warning("写入档位熔断状态失败（冷却仍在内存生效）：%s", exc)

    # ── 内部选档 ──────────────────────────────────────────────

    def _exploit(self, available: list[float]) -> float:
        best_score = max(self.state(factor).score for factor in available)
        tied = [factor for factor in available if self.state(factor).score == best_score]
        if self._base in tied:
            return self._base
        return min(tied, key=lambda factor: abs(factor - self._base))

    def _explore(self, available: list[float]) -> float:
        index = self._tiers.index(self._current)
        neighbours = [
            self._tiers[offset]
            for offset in (index - 1, index + 1)
            if 0 <= offset < len(self._tiers)
        ]
        candidates = [factor for factor in neighbours if factor in available]
        if not candidates:
            return self._exploit(available)
        return self._rng.choice(candidates)
