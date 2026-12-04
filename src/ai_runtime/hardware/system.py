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
    detected_at: str


def detect_os() -> OSInfo:
    return OSInfo(
        system=platform.system(),
        release=platform.release(),
        version=platform.version(),
        architecture=platform.machine(),
    )


def detect_system() -> SystemInfo:
    return SystemInfo(
        os=detect_os(),
        cpu=detect_cpu(),
        memory=detect_memory(),
        detected_at=datetime.now(
            timezone.utc
        ).isoformat(),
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