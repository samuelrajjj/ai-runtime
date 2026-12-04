import platform
import subprocess

from dataclasses import dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True)
class CPUInfo:
    model: str | None
    vendor: str | None
    architecture: str
    physical_cores: int | None
    logical_cores: int | None
    available_logical_cores: int | None


def get_linux_cpu_identity() -> tuple[
    str | None, str | None
]:
    data = {}

    try:
        content = Path("/proc/cpuinfo").read_text(
            encoding="utf-8"
        )
    except OSError:
        return None, None

    # Inspect the first logical processor
    for line in content.splitlines():
        if not line.strip() and data:
            break

        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        data[key.strip()] = value.strip()

    return (
        data.get("model name"),
        data.get("vendor_id"),
    )


def get_windows_cpu_identity() -> tuple[
    str | None, str | None
]:
    import json

    command = (
        "Get-CimInstance -ClassName Win32_Processor | "
        "Select-Object -First 1 Name, Manufacturer | "
        "ConvertTo-Json -Compress"
    )

    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )

        data = json.loads(result.stdout)

        return (
            data.get("Name", "").strip() or None,
            data.get("Manufacturer"),
        )

    except (
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ):
        return None, None


def detect_cpu() -> CPUInfo:
    system = platform.system()

    match system:
        case "Linux":
            model, vendor = get_linux_cpu_identity()

        case "Windows":
            model, vendor = get_windows_cpu_identity()

        case _:
            model = platform.processor() or None
            vendor = None

    architecture = platform.machine().lower()

    if architecture in ("amd64", "x86_64"):
        architecture = "x86_64"

    try:
        available_cores = len(
            psutil.Process().cpu_affinity()
        )

    except (
        AttributeError,
        NotImplementedError,
        OSError,
        psutil.Error,
    ):
        available_cores = None

    return CPUInfo(
        model=model,
        vendor=vendor,
        architecture=architecture,
        physical_cores=psutil.cpu_count(
            logical=False
        ),
        logical_cores=psutil.cpu_count(
            logical=True
        ),
        available_logical_cores=available_cores,
    )