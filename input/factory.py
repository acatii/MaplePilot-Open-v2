"""输入后端工厂：按配置返回后端；MVP 只返回 software。

MVP 阶段 hardware_isolation / vm_isolated 只保留接口位置，
任何请求都 raise NotImplementedError（硬约束 6）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .backend import InputBackend, ScreenBounds
from .software import SoftwareInputBackend

BACKEND_SOFTWARE = "software"
BACKEND_HARDWARE_ISOLATION = "hardware_isolation"
BACKEND_VM_ISOLATED = "vm_isolated"

#: MVP 阶段只保留接口、不实现的后端。
RESERVED_BACKENDS: tuple[str, ...] = (BACKEND_HARDWARE_ISOLATION, BACKEND_VM_ISOLATED)

#: 默认目标屏幕范围（1920x1080，后续由 capture 层按真实窗口覆盖）。
DEFAULT_SCREEN_BOUNDS = ScreenBounds(width=1920, height=1080)


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """输入后端配置。"""

    kind: str = BACKEND_SOFTWARE
    bounds: ScreenBounds = DEFAULT_SCREEN_BOUNDS

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> BackendConfig:
        """从配置字典构造（供后续 core 配置层调用）。"""
        kind = str(data.get("kind", BACKEND_SOFTWARE))
        width = int(data.get("width", DEFAULT_SCREEN_BOUNDS.width))
        height = int(data.get("height", DEFAULT_SCREEN_BOUNDS.height))
        return cls(kind=kind, bounds=ScreenBounds(width=width, height=height))


def create_backend(
    config: BackendConfig | None = None,
    *,
    pydirectinput_module: Any | None = None,
) -> InputBackend:
    """按配置创建输入后端。

    pydirectinput_module 仅用于测试注入假模块；生产环境保持 None。
    """
    cfg = BackendConfig() if config is None else config
    if cfg.kind == BACKEND_SOFTWARE:
        return SoftwareInputBackend(bounds=cfg.bounds, module=pydirectinput_module)
    if cfg.kind in RESERVED_BACKENDS:
        raise NotImplementedError(
            f"后端 {cfg.kind!r} 在 MVP 阶段只保留接口、未实现（硬约束 6）"
        )
    raise NotImplementedError(
        f"未知输入后端 {cfg.kind!r}；MVP 阶段仅支持 {BACKEND_SOFTWARE!r}"
    )
