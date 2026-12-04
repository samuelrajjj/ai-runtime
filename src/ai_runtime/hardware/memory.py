from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class MemoryInfo:
    total_bytes: int
    available_bytes: int
    used_bytes: int
    utilization_percent: float
    swap_total_bytes: int
    swap_used_bytes: int


def detect_memory() -> MemoryInfo:
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return MemoryInfo(
        total_bytes=memory.total,
        available_bytes=memory.available,
        used_bytes=memory.total - memory.available,
        utilization_percent=memory.percent,
        swap_total_bytes=swap.total,
        swap_used_bytes=swap.used,
    )