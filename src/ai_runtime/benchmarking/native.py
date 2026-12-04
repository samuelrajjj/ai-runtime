import json
import math
import os
import subprocess
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_runtime.paths import LLAMA_CPP_DIR

from ai_runtime.runtimes.llama_cpp import (
    LLAMA_VERSION,
    find_executable,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    prompt_tokens: int = 512
    generation_tokens: int = 128

    repetitions: int = 3

    threads: int = 6

    gpu_layers: int = 999

    batch_size: int = 512
    micro_batch_size: int = 128

    flash_attention: str = "auto"

    cache_type_k: str = "f16"
    cache_type_v: str = "f16"

    cpu_only: bool = False

@dataclass(frozen=True)
class BenchmarkMeasurement:
    workload: str

    prompt_tokens: int
    generation_tokens: int

    average_tokens_per_second: float
    stddev_tokens_per_second: float

    samples_tokens_per_second: tuple[float, ...]

    @property
    def coefficient_of_variation(self) -> float:

        return (
            self.stddev_tokens_per_second
            / self.average_tokens_per_second
        )


@dataclass(frozen=True)
class BenchmarkResult:
    runtime_version: str
    model_path: str

    config: BenchmarkConfig

    measurements: tuple[
        BenchmarkMeasurement, ...
    ]

    elapsed_seconds: float

    raw_results: list[dict[str, Any]]

def validate_benchmark_config(
    config: BenchmarkConfig,
) -> None:

    positive_fields = {
        "prompt_tokens": config.prompt_tokens,
        "generation_tokens": config.generation_tokens,
        "repetitions": config.repetitions,
        "threads": config.threads,
        "batch_size": config.batch_size,
        "micro_batch_size": config.micro_batch_size,
    }

    for name, value in positive_fields.items():

        if type(value) is not int or value <= 0:
            raise ValueError(
                f"Invalid benchmark parameter: {name}"
            )

    if config.micro_batch_size > config.batch_size:
        raise ValueError(
            "Micro-batch cannot exceed batch size."
        )

    if config.gpu_layers < 0:
        raise ValueError(
            "GPU layers cannot be negative."
        )

    if config.flash_attention not in (
        "auto", "on", "off"
    ):
        raise ValueError(
            "Invalid flash attention configuration."
        )

    if config.cpu_only and config.gpu_layers != 0:
        raise ValueError(
            "CPU-only requires zero GPU layers."
        )
    
def build_benchmark_args(
    model: Path,
    config: BenchmarkConfig,
) -> list[str]:

    validate_benchmark_config(config)

    args = [
        "-m", str(model.resolve()),

        "-p", str(config.prompt_tokens),

        "-n", str(config.generation_tokens),

        "-r", str(config.repetitions),

        "-t", str(config.threads),

        "-ngl", str(config.gpu_layers),

        "-b", str(config.batch_size),

        "-ub", str(config.micro_batch_size),

        "-fa", config.flash_attention,

        "-ctk", config.cache_type_k,

        "-ctv", config.cache_type_v,

        "-o", "json",
    ]

    if config.cpu_only:

        args.extend([
            "--device", "none",
            "--no-op-offload", "1",
        ])

    return args

def parse_benchmark_results(
    output: str,
    config: BenchmarkConfig,
) -> tuple[
    tuple[BenchmarkMeasurement, ...],
    list[dict[str, Any]],
]:

    data = json.loads(output)

    if not isinstance(data, list):
        raise ValueError(
            "Expected a JSON benchmark array."
        )

    expected = {
        (config.prompt_tokens, 0): "pp",
        (0, config.generation_tokens): "tg",
    }

    measurements = {}

    for entry in data:

        if not isinstance(entry, dict):
            raise ValueError(
                "Invalid benchmark record."
            )

        key = (
            entry.get("n_prompt"),
            entry.get("n_gen"),
        )

        workload = expected.get(key)

        if workload is None:
            raise ValueError(
                f"Unexpected benchmark workload: {key}"
            )

        if workload in measurements:
            raise ValueError(
                f"Duplicate benchmark workload: {workload}"
            )

        average = entry.get("avg_ts")
        deviation = entry.get("stddev_ts")
        samples = entry.get("samples_ts")

        if (
            type(average) not in (int, float)
            or not math.isfinite(average)
            or average <= 0
        ):
            raise ValueError(
                "Invalid average throughput."
            )

        if (
            type(deviation) not in (int, float)
            or not math.isfinite(deviation)
            or deviation < 0
        ):
            raise ValueError(
                "Invalid throughput deviation."
            )

        if (
            not isinstance(samples, list)
            or len(samples) != config.repetitions
        ):
            raise ValueError(
                "Invalid repetition count."
            )

        if any(
            type(sample) not in (int, float)
            or not math.isfinite(sample)
            or sample <= 0
            for sample in samples
        ):
            raise ValueError(
                "Invalid throughput sample."
            )

        measurements[workload] = (
            BenchmarkMeasurement(
                workload=workload,

                prompt_tokens=key[0],
                generation_tokens=key[1],

                average_tokens_per_second=float(
                    average
                ),

                stddev_tokens_per_second=float(
                    deviation
                ),

                samples_tokens_per_second=tuple(
                    map(float, samples)
                ),
            )
        )

    if set(measurements) != {"pp", "tg"}:
        raise ValueError(
            "Incomplete benchmark results."
        )

    return (
        (
            measurements["pp"],
            measurements["tg"],
        ),
        data,
    )

def run_benchmark(
    model: Path,
    config: BenchmarkConfig,
    timeout: float = 600,
) -> BenchmarkResult:

    model = model.expanduser().resolve()

    if not model.is_file():
        raise FileNotFoundError(model)

    directory = (
        LLAMA_CPP_DIR
        / LLAMA_VERSION
        / "vulkan"
    )

    executable = find_executable(
        directory,
        "llama-bench",
    ).resolve()

    args = build_benchmark_args(
        model,
        config,
    )

    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLAMA_ARG_")
        and key != "HF_TOKEN"
    }

    started_at = time.perf_counter()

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
            "Benchmark exceeded its timeout."
        ) from exc

    except subprocess.CalledProcessError as exc:

        raise RuntimeError(
            f"Benchmark failed ({exc.returncode}):\n"
            + (exc.stderr or exc.stdout or str(exc))
        ) from exc

    elapsed = (
        time.perf_counter() - started_at
    )

    measurements, raw = parse_benchmark_results(
        result.stdout,
        config,
    )

    return BenchmarkResult(
        runtime_version=LLAMA_VERSION,

        model_path=str(model),

        config=config,

        measurements=measurements,

        elapsed_seconds=elapsed,

        raw_results=raw,
    )

def main() -> None:
    import argparse

    from dataclasses import asdict

    from ai_runtime.models.registry import (
        get_registered_summary,
    )

    parser = argparse.ArgumentParser(
        description="AI Runtime native benchmark"
    )

    parser.add_argument("model", type=Path)

    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--generation-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=6,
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
        default=128,
    )

    parser.add_argument(
        "--flash-attention",
        choices=["auto", "on", "off"],
        default="auto",
    )

    parser.add_argument(
        "--cpu-only",
        action="store_true",
    )

    parser.add_argument(
        "--raw",
        action="store_true",
    )

    args = parser.parse_args()

    config = BenchmarkConfig(
        prompt_tokens=args.prompt_tokens,

        generation_tokens=args.generation_tokens,

        repetitions=args.repetitions,

        threads=args.threads,

        gpu_layers=(
            0 if args.cpu_only
            else args.gpu_layers
        ),

        batch_size=args.batch_size,

        micro_batch_size=args.micro_batch_size,

        flash_attention=args.flash_attention,

        cpu_only=args.cpu_only,
    )

    try:
        validate_benchmark_config(config)

        summary = get_registered_summary(
            args.model
        )

        if max(
            config.prompt_tokens,
            config.generation_tokens,
        ) > summary["context_length"]:

            raise ValueError(
                "Benchmark exceeds model context limit."
            )

        result = run_benchmark(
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

        "runtime_version": result.runtime_version,

        "configuration": asdict(result.config),

        "elapsed_seconds": result.elapsed_seconds,

        "measurements": [
            {
                **asdict(measurement),

                "variation_percent": round(
                    measurement.coefficient_of_variation
                    * 100,
                    2,
                ),
            }
            for measurement in result.measurements
        ],
    }

    if args.raw:
        output["raw_results"] = result.raw_results

    print(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()