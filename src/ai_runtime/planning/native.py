import os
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
class ProjectionConfig:
    context_length: int = 4096
    gpu_layers: int = 999
    batch_size: int = 512
    micro_batch_size: int = 512
    sequences: int = 1

    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    flash_attention: str = "auto"


@dataclass(frozen=True)
class DeviceMemoryProjection:
    device: str
    model_mib: int
    context_mib: int
    compute_mib: int

    @property
    def total_mib(self) -> int:
        return (
            self.model_mib
            + self.context_mib
            + self.compute_mib
        )


@dataclass(frozen=True)
class NativeProjection:
    runtime_version: str
    config: ProjectionConfig
    devices: list[DeviceMemoryProjection]

    @property
    def total_mib(self) -> int:
        return sum(
            device.total_mib
            for device in self.devices
        )
    

def parse_memory_projection(
    output: str,
) -> list[DeviceMemoryProjection]:

    devices = {}

    pattern = re.compile(
        r"([A-Za-z0-9_.:-]+)\s+"
        r"(\d+)\s+"
        r"(\d+)\s+"
        r"(\d+)"
    )

    for line in output.splitlines():
        line = line.strip()

        if not line:
            continue

        match = pattern.fullmatch(line)

        if match is None:
            raise ValueError(
                f"Unexpected projection output: {line}"
            )

        device, model, context, compute = (
            match.groups()
        )

        if device in devices:
            raise ValueError(
                f"Duplicate device: {device}"
            )

        devices[device] = DeviceMemoryProjection(
            device=device,
            model_mib=int(model),
            context_mib=int(context),
            compute_mib=int(compute),
        )

    if "Host" not in devices:
        raise ValueError(
            "Host memory projection missing."
        )

    return list(devices.values())


def validate_config(
    config: ProjectionConfig,
) -> None:

    if config.context_length <= 0:
        raise ValueError("Invalid context length.")

    if config.gpu_layers < -2:
        raise ValueError("Invalid GPU layer count.")

    if config.batch_size <= 0:
        raise ValueError("Invalid batch size.")

    if not (
        0 < config.micro_batch_size
        <= config.batch_size
    ):
        raise ValueError("Invalid micro-batch size.")

    if config.sequences <= 0:
        raise ValueError("Invalid sequence count.")

    if config.flash_attention not in (
        "on", "off", "auto"
    ):
        raise ValueError(
            "Invalid flash attention mode."
        )


def build_projection_args(
    model_path: Path,
    config: ProjectionConfig,
) -> list[str]:

    validate_config(config)

    return [
        "-m", str(model_path.resolve()),

        "-c", str(config.context_length),

        "-ngl", str(config.gpu_layers),

        "-b", str(config.batch_size),

        "-ub", str(config.micro_batch_size),

        "-np", str(config.sequences),

        "-ctk", config.cache_type_k,

        "-ctv", config.cache_type_v,

        "-fa", config.flash_attention,

        "--fit-print", "on",
    ]


def project_memory(
    model_path: Path,
    config: ProjectionConfig,
    timeout: float = 120,
) -> NativeProjection:

    model_path = (
        model_path.expanduser().resolve()
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    install_dir = (
        LLAMA_CPP_DIR
        / LLAMA_VERSION
        / "vulkan"
    )

    executable = find_executable(
        install_dir,
        "llama-fit-params",
    ).resolve()

    args = build_projection_args(
        model_path,
        config,
    )

    # Avoid inherited llama.cpp argument overrides
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLAMA_ARG_")
    }

    try:
        result = subprocess.run(
            [str(executable), *args],
            cwd=executable.parent,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=True,
        )

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Native memory projection timed out."
        ) from exc

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Native memory projection failed:\n"
            + (exc.stderr or exc.stdout or str(exc))
        ) from exc

    devices = parse_memory_projection(
        result.stdout
    )

    return NativeProjection(
        runtime_version=LLAMA_VERSION,
        config=config,
        devices=devices,
    )

def main() -> None:
    import argparse
    import json

    from dataclasses import asdict

    from ai_runtime.models.registry import (
        get_registered_summary,
    )

    from ai_runtime.planning.memory import (
        estimate_memory,
    )

    parser = argparse.ArgumentParser(
        description="Native runtime memory projection"
    )

    parser.add_argument("model", type=Path)

    parser.add_argument(
        "--context",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=999,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--flash-attention",
        choices=["on", "off", "auto"],
        default="auto",
    )

    args = parser.parse_args()

    config = ProjectionConfig(
        context_length=args.context,
        gpu_layers=args.gpu_layers,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        flash_attention=args.flash_attention,
    )

    try:
        summary = get_registered_summary(
            args.model
        )

        maximum_context = summary.get(
            "context_length"
        )

        if (
            isinstance(maximum_context, int)
            and config.context_length > maximum_context
        ):
            raise ValueError(
                "Requested context exceeds model limit."
            )

        native = project_memory(
            args.model,
            config,
        )

    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )

    output = {
        "model": summary["name"],

        "runtime_version": native.runtime_version,

        "configuration": asdict(config),

        "devices": [
            {
                **asdict(device),
                "total_mib": device.total_mib,
            }
            for device in native.devices
        ],

        "native_total_mib": native.total_mib,

        "native_total_gib": round(
            native.total_mib / 1024,
            3,
        ),
    }

    # Analytical comparison is currently Qwen3.5-only
    if summary["architecture"] == "qwen35":
        analytical = estimate_memory(
            summary,
            config.context_length,
        )

        analytical_mib = (
            analytical.total_bytes / MIB
        )

        output["comparison"] = {
            "analytical_mib": round(
                analytical_mib, 2
            ),

            "native_mib": native.total_mib,

            "difference_mib": round(
                analytical_mib - native.total_mib,
                2,
            ),
        }

    print(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()