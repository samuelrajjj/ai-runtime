import re
import subprocess

from dataclasses import dataclass
from pathlib import Path

from ai_runtime.paths import LLAMA_CPP_DIR

from ai_runtime.runtimes.llama_cpp import (
    LLAMA_VERSION,
    find_executable,
)


MIB = 1024 ** 2


@dataclass(frozen=True)
class GPUCapabilities:
    unified_memory: bool | None
    resizable_bar: bool | None
    fp16: bool | None
    bf16: bool | None
    fp4: bool | None
    subgroup_size: int | None
    workgroup_shared_memory_bytes: int | None
    integer_dot_product: bool | None
    matrix_cores: str | None


@dataclass(frozen=True)
class GPUInfo:
    device_id: str
    name: str
    backend: str
    total_memory_bytes: int
    available_memory_bytes: int
    capabilities: GPUCapabilities | None


@dataclass(frozen=True)
class GPUDiscoveryResult:
    status: str
    devices: list[GPUInfo]
    error: str | None = None


def parse_bool(value: str | None) -> bool | None:
    match value:
        case "1":
            return True

        case "0":
            return False

        case _:
            return None


def parse_int(value: str | None) -> int | None:
    if value is None:
        return None

    try:
        return int(value)

    except ValueError:
        return None


def parse_vulkan_capabilities(
    output: str,
) -> dict[str, GPUCapabilities]:

    capabilities = {}

    pattern = re.compile(
        r"ggml_vulkan:\s*(\d+)\s*=\s*"
        r"([^|\r\n]+)\|([^\r\n]+)"
    )

    for match in pattern.finditer(output):
        index = match.group(1)
        fields = match.group(3)

        properties = {}

        for field in fields.split("|"):
            key, separator, value = field.partition(":")

            if separator:
                properties[key.strip()] = value.strip()

        device_id = f"Vulkan{index}"

        capabilities[device_id] = GPUCapabilities(
            unified_memory=parse_bool(
                properties.get("uma")
            ),

            resizable_bar=parse_bool(
                properties.get("rebar")
            ),

            fp16=parse_bool(
                properties.get("fp16")
            ),

            bf16=parse_bool(
                properties.get("bf16")
            ),

            fp4=parse_bool(
                properties.get("fp4")
            ),

            subgroup_size=parse_int(
                properties.get("warp size")
            ),

            workgroup_shared_memory_bytes=parse_int(
                properties.get("shared memory")
            ),

            integer_dot_product=parse_bool(
                properties.get("int dot")
            ),

            matrix_cores=properties.get(
                "matrix cores"
            ),
        )

    return capabilities

def parse_vulkan_devices(
    output: str,
) -> list[GPUInfo]:

    capabilities = parse_vulkan_capabilities(output)

    devices = {}

    pattern = re.compile(
        r"^\s*(Vulkan\d+):\s*(.+?)\s*"
        r"\((\d+)\s*MiB,\s*"
        r"(\d+)\s*MiB\s+free\)\s*$",
        re.MULTILINE,
    )

    for match in pattern.finditer(output):
        device_id = match.group(1)
        name = match.group(2)

        total_mib = int(match.group(3))
        available_mib = int(match.group(4))

        devices[device_id] = GPUInfo(
            device_id=device_id,
            name=name,
            backend="vulkan",

            total_memory_bytes=total_mib * MIB,
            available_memory_bytes=available_mib * MIB,

            capabilities=capabilities.get(device_id),
        )

    return list(devices.values())

def detect_gpus() -> GPUDiscoveryResult:

    install_dir = (
        LLAMA_CPP_DIR
        / LLAMA_VERSION
        / "vulkan"
    )

    try:
        executable = find_executable(
            install_dir,
            "llama-bench",
        ).resolve()

    except (OSError, RuntimeError) as exc:
        return GPUDiscoveryResult(
            status="unavailable",
            devices=[],
            error=str(exc),
        )

    try:
        result = subprocess.run(
            [
                str(executable),
                "--list-devices",
            ],
            cwd=executable.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=True,
        )

    except subprocess.TimeoutExpired:
        return GPUDiscoveryResult(
            status="error",
            devices=[],
            error="GPU discovery timed out.",
        )

    except subprocess.CalledProcessError as exc:
        return GPUDiscoveryResult(
            status="error",
            devices=[],
            error=(
                exc.stderr
                or exc.stdout
                or str(exc)
            ).strip(),
        )

    except OSError as exc:
        return GPUDiscoveryResult(
            status="error",
            devices=[],
            error=str(exc),
        )

    output = result.stdout + "\n" + result.stderr

    devices = parse_vulkan_devices(output)

    if "Available devices:" not in output:
        return GPUDiscoveryResult(
            status="error",
            devices=[],
            error="Unrecognized device discovery output.",
        )

    if not devices:
        if re.search(r"Vulkan\d+:", output):
            return GPUDiscoveryResult(
                status="error",
                devices=[],
                error="Unable to parse Vulkan devices.",
            )

        return GPUDiscoveryResult(
            status="no_devices",
            devices=[],
        )

    return GPUDiscoveryResult(
        status="ok",
        devices=devices,
    )
