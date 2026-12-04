import platform
import re
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DRM_ROOT = Path("/sys/class/drm")


@dataclass(frozen=True)
class GPUTelemetrySample:
    device_id: str
    timestamp: float

    utilization_percent: int | None

    memory_busy_percent: int | None

    vram_total_bytes: int | None
    vram_used_bytes: int | None

    gtt_total_bytes: int | None
    gtt_used_bytes: int | None

class GPUTelemetryProvider(Protocol):

    @property
    def device_id(self) -> str:
        ...

    def sample(self) -> GPUTelemetrySample:
        ...

def read_optional_int(
    path: Path,
) -> int | None:

    try:
        value = int(
            path.read_text().strip()
        )

    except (OSError, ValueError):
        return None

    if value < 0:
        return None

    return value


def read_optional_percent(
    path: Path,
) -> int | None:

    value = read_optional_int(path)

    if value is None or value > 100:
        return None

    return value

class AMDGPULinuxProvider:

    def __init__(
        self,
        device_path: Path,
    ):

        self.device_path = device_path.resolve()

    @property
    def device_id(self) -> str:

        return (
            "amdgpu:"
            + self.device_path.name
        )

    def sample(self) -> GPUTelemetrySample:

        path = self.device_path

        return GPUTelemetrySample(
            device_id=self.device_id,

            timestamp=time.monotonic(),

            utilization_percent=(
                read_optional_percent(
                    path / "gpu_busy_percent"
                )
            ),

            memory_busy_percent=(
                read_optional_percent(
                    path / "mem_busy_percent"
                )
            ),

            vram_total_bytes=(
                read_optional_int(
                    path / "mem_info_vram_total"
                )
            ),

            vram_used_bytes=(
                read_optional_int(
                    path / "mem_info_vram_used"
                )
            ),

            gtt_total_bytes=(
                read_optional_int(
                    path / "mem_info_gtt_total"
                )
            ),

            gtt_used_bytes=(
                read_optional_int(
                    path / "mem_info_gtt_used"
                )
            ),
        )
    
def discover_gpu_providers(
    drm_root: Path = DRM_ROOT,
) -> list[GPUTelemetryProvider]:

    if platform.system() != "Linux":
        return []

    providers = []
    seen_devices = set()

    for card in sorted(
        drm_root.glob("card*")
    ):

        if not re.fullmatch(
            r"card\d+",
            card.name,
        ):
            continue

        device = card / "device"

        try:
            vendor = (
                device / "vendor"
            ).read_text().strip().lower()

            driver = (
                device / "driver"
            ).resolve(strict=True).name

            resolved = device.resolve(
                strict=True
            )

        except OSError:
            continue

        if resolved in seen_devices:
            continue

        if (
            vendor == "0x1002"
            and driver == "amdgpu"
        ):

            providers.append(
                AMDGPULinuxProvider(
                    resolved
                )
            )

            seen_devices.add(resolved)

    return providers

@dataclass(frozen=True)
class GPUMetricSummary:
    sample_count: int

    initial: int | None
    final: int | None
    peak: int | None
    average: float | None


@dataclass(frozen=True)
class GPUTelemetrySummary:
    device_id: str

    utilization_percent: GPUMetricSummary

    memory_busy_percent: GPUMetricSummary

    vram_used_bytes: GPUMetricSummary

    gtt_used_bytes: GPUMetricSummary

class MetricAccumulator:

    def __init__(self):

        self.count = 0
        self.total = 0

        self.initial = None
        self.final = None
        self.peak = None

    def add(
        self,
        value: int | None,
    ) -> None:

        if value is None:
            return

        if self.count == 0:
            self.initial = value
            self.peak = value

        else:
            self.peak = max(
                self.peak,
                value,
            )

        self.final = value

        self.total += value
        self.count += 1

    def summarize(self) -> GPUMetricSummary:

        return GPUMetricSummary(
            sample_count=self.count,

            initial=self.initial,

            final=self.final,

            peak=self.peak,

            average=(
                self.total / self.count
                if self.count
                else None
            ),
        )
    
class GPUAccumulator:

    def __init__(
        self,
        device_id: str,
    ):

        self.device_id = device_id

        self.utilization = MetricAccumulator()

        self.memory_busy = MetricAccumulator()

        self.vram = MetricAccumulator()

        self.gtt = MetricAccumulator()

    def add(
        self,
        sample: GPUTelemetrySample,
    ) -> None:

        if sample.device_id != self.device_id:
            raise ValueError(
                "GPU device mismatch."
            )

        self.utilization.add(
            sample.utilization_percent
        )

        self.memory_busy.add(
            sample.memory_busy_percent
        )

        self.vram.add(
            sample.vram_used_bytes
        )

        self.gtt.add(
            sample.gtt_used_bytes
        )

    def summarize(self) -> GPUTelemetrySummary:

        return GPUTelemetrySummary(
            device_id=self.device_id,

            utilization_percent=(
                self.utilization.summarize()
            ),

            memory_busy_percent=(
                self.memory_busy.summarize()
            ),

            vram_used_bytes=(
                self.vram.summarize()
            ),

            gtt_used_bytes=(
                self.gtt.summarize()
            ),
        )