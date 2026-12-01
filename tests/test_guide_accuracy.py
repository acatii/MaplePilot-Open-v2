"""真机验证指南的数值必须与代码一致（防止指南说能走、代码走不到）。

为什么需要这个测试
==================

第一版指南让老板"往右走 100 像素"，但实测每次按键只走 3~4 像素、
循环上限只有 5 次——最多走 20 像素。
照指南操作必然失败，而且会误判成"代码有问题"。

指南里的数字一旦和代码脱节，老板就跑白工。
所以把关键数字锁进测试。
"""
from __future__ import annotations

import re
from pathlib import Path

from loop.runner import MAX_ITERATIONS

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "GUIDE_NO_OSCILLATION_TEST.md"

#: 【实测】2026-11-28 真机每次按键位移（小地图像素）。见 docs/FIELD_TEST_2026-11-28.md
MEASURED_PX_PER_PRESS = 4.0
#: 安全余量：目标距离不能顶到理论上限，否则容易刚好差一步。
SAFETY_MARGIN = 0.75


def _guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def test_guide_states_iteration_cap_correctly() -> None:
    """指南里的"最多按几次"必须等于代码里的 MAX_ITERATIONS。"""
    text = _guide()
    assert f"**{MAX_ITERATIONS} 次**" in text or f"{MAX_ITERATIONS} 次" in text, (
        f"指南没有写明循环上限 {MAX_ITERATIONS} 次"
    )


def test_guide_recommended_goal_is_reachable() -> None:
    """**核心**：指南推荐的 --goal 距离必须能在 MAX_ITERATIONS 内走到。"""
    text = _guide()
    # 排除"反例"那一行（指南故意用它演示"目标太远会走不到"）。
    lines = [ln for ln in text.splitlines() if "❌" not in ln]
    matches = re.findall(r'--goal "(\d+),(\d+)"', "\n".join(lines))
    assert matches, "指南里没有找到 --goal 示例"

    max_reachable = MEASURED_PX_PER_PRESS * MAX_ITERATIONS * SAFETY_MARGIN
    for xs, ys in matches:
        x, y = int(xs), int(ys)
        # 只检查"推荐"那一条（距离起点 60,40 最近的）。
        # 其它示例可能是 dry-run 的 (0,0) 或路线模式的大坐标。
        if x == 0 and y == 0:
            continue
        distance = abs(x - 60) + abs(y - 40)
        if distance == 0:
            continue
        # 大坐标（>200）属于路线模式示例，不受直线模式距离限制。
        if x > 200 or y > 200:
            continue
        assert distance <= max_reachable + 1, (
            f"指南推荐的 --goal ({x},{y}) 距离起点 {distance} 像素，"
            f"但 {MAX_ITERATIONS} 次按键最多走 {max_reachable:.0f} 像素，"
            "照此操作必然走不到"
        )


def test_guide_warns_about_unreachable_goals() -> None:
    """指南必须明确警告"目标设太远会走不到"。"""
    text = _guide()
    assert "走不到" in text, "指南应警告目标过远会走不到"
    assert "最大循环次数" in text, "指南应说明失败时会出现什么报错"


def test_guide_documents_pixels_per_press() -> None:
    """指南必须写明每次按键的实测位移。"""
    text = _guide()
    assert "3~4 像素" in text or "3~4" in text, (
        "指南应写明每次按键实测位移 3~4 像素，否则老板无法估算目标距离"
    )
