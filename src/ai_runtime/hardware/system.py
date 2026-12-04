import json
import platform

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from ai_runtime.hardware.cpu import (
    CPUInfo,
    detect_cpu,
)

from ai_runtime.hardware.memory import (
    MemoryInfo,
    detect_memory,
)

from ai_runtime.hardware.gpu import (
    GPUDiscoveryResult,
    detect_gpus,
)

from ai_runtime.hardware.topology import (
    CPUTopology,
    detect_cpu_topology,
)


@dataclass(frozen=True)
class OSInfo:
    system: str
    release: str
    version: str
    architecture: str


@dataclass(frozen=True)
class SystemInfo:
    os: OSInfo
    cpu: CPUInfo
    memory: MemoryInfo
    gpu: GPUDiscoveryResult
    cpu_topology: CPUTopology | None
    detected_at: str
    cpu_topology_error: str | None = None


def detect_os() -> OSInfo:
    return OSInfo(
        system=platform.system(),
        release=platform.release(),
        version=platform.version(),
        architecture=platform.machine(),
    )


def detect_system() -> SystemInfo:
    os_info = detect_os()
    cpu = detect_cpu()
    gpu = detect_gpus()

    topology = None
    topology_error = None

    try:
        topology = detect_cpu_topology()

    except (
        OSError,
        ValueError,
        RuntimeError,
        AttributeError,
    ) as exc:
        topology_error = str(exc)

    memory = detect_memory()

    return SystemInfo(
        os=os_info,
        cpu=cpu,
        memory=memory,
        gpu=gpu,
        cpu_topology=topology,

        detected_at=datetime.now(
            timezone.utc
        ).isoformat(),

        cpu_topology_error=topology_error,
    )


def main() -> None:
    system = detect_system()

    print(
        json.dumps(
            asdict(system),
            indent=4,
        )
    )


if __name__ == "__main__":
    main()