"""巡逻目标与视觉虚拟网格兜底。

网格语义
========
小地图白框内归一化坐标 ``[0.0, 1.0]``，按 ``3x2``（默认）或 ``3x3`` 切分。
每格记录「上次访问时间」和「新鲜度 EMA」，优先去最久没去过的格子，
避免在两个格子之间来回横跳。

视觉兜底
========
自定位丢失时（小地图找不到白框 / 模板匹配失败），不再依赖「当前位置」，
改为按固定顺序轮询全部格子（sweep）。这是一种保守策略：宁可多走一点，
也不要在原地反复试探导致卡死。
"""

from __future__ import annotations

from dataclasses import dataclass

#: 坐标归一化边界。
_EDGE_EPSILON = 1e-9

#: 新鲜度 EMA 系数。
FRESHNESS_ALPHA = 0.2


@dataclass(frozen=True, slots=True)
class CellTarget:
    """一个巡逻目标点（归一化坐标）。"""

    index: int
    u: float
    v: float


class VirtualGrid:
    """把归一化小地图切成网格，并维护访问账本。"""

    def __init__(self, *, cols: int = 3, rows: int = 2) -> None:
        if cols <= 0 or rows <= 0:
            raise ValueError(f"网格尺寸必须为正：{cols}x{rows}")
        self._cols = cols
        self._rows = rows
        size = cols * rows
        self._last_visit = [float("-inf")] * size
        self._freshness = [0.0] * size
        self._sweep_cursor = 0

    @property
    def cols(self) -> int:
        """列数。"""
        return self._cols

    @property
    def rows(self) -> int:
        """行数。"""
        return self._rows

    @property
    def size(self) -> int:
        """格子总数。"""
        return len(self._last_visit)

    def index_of(self, u: float, v: float) -> int:
        """把归一化坐标映射到格子索引；越界坐标钳到边界。"""
        col = min(max(int(self._clamp(u) * self._cols), 0), self._cols - 1)
        row = min(max(int(self._clamp(v) * self._rows), 0), self._rows - 1)
        return row * self._cols + col

    def center_of(self, index: int) -> CellTarget:
        """返回格子中心点。"""
        if not 0 <= index < self.size:
            raise IndexError(f"格子索引越界：{index}")
        col = index % self._cols
        row = index // self._cols
        return CellTarget(
            index=index,
            u=(col + 0.5) / self._cols,
            v=(row + 0.5) / self._rows,
        )

    def mark_visit(self, u: float, v: float, *, now: float) -> int:
        """记录一次到访，返回格子索引。"""
        index = self.index_of(u, v)
        self._last_visit[index] = now
        self._freshness[index] = (
            1.0 - FRESHNESS_ALPHA
        ) * self._freshness[index] + FRESHNESS_ALPHA
        return index

    def freshness_of(self, index: int) -> float:
        """格子新鲜度（越接近 1 表示刚去过）。"""
        return self._freshness[index]

    def stalest_index(self) -> int:
        """最久没去过的格子；并列时取索引最小者，保证可复现。"""
        oldest = min(self._last_visit)
        return self._last_visit.index(oldest)

    def next_target(self) -> CellTarget:
        """返回最久未访问格子的中心。"""
        return self.center_of(self.stalest_index())

    def sweep_target(self) -> CellTarget:
        """按固定顺序轮询格子（视觉定位丢失时的兜底）。"""
        target = self.center_of(self._sweep_cursor)
        self._sweep_cursor = (self._sweep_cursor + 1) % self.size
        return target

    def snapshot(self) -> tuple[float, ...]:
        """返回新鲜度快照，便于日志与测试。"""
        return tuple(self._freshness)

    @staticmethod
    def _clamp(value: float) -> float:
        return min(max(value, 0.0), 1.0 - _EDGE_EPSILON)


class PatrolPlanner:
    """巡逻决策：能定位就用最旧格子，定位丢了就按网格扫。"""

    def __init__(self, grid: VirtualGrid | None = None) -> None:
        self._grid = grid if grid is not None else VirtualGrid()

    @property
    def grid(self) -> VirtualGrid:
        """底层网格（只读用途）。"""
        return self._grid

    def observe(self, u: float, v: float, *, now: float) -> int:
        """上报一次当前所在格。"""
        return self._grid.mark_visit(u, v, now=now)

    def next_target(self, *, located: bool, now: float) -> CellTarget:
        """选择下一个巡逻目标。

        ``located`` 为 False 时说明自定位不可信，使用视觉虚拟网格兜底。
        """
        if located:
            return self._grid.next_target()
        return self._grid.sweep_target()
