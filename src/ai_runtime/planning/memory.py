from dataclasses import dataclass
from typing import Any

from ai_runtime.hardware.system import SystemInfo


MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass(frozen=True)
class MemoryEstimate:
    context_length: int
    attention_layers: int
    recurrent_layers: int

    weights_bytes: int
    kv_cache_bytes: int
    recurrent_state_bytes: int
    overhead_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.kv_cache_bytes
            + self.recurrent_state_bytes
            + self.overhead_bytes
        )


@dataclass(frozen=True)
class MemoryBudget:
    device: str
    available_bytes: int
    reserve_bytes: int
    usable_bytes: int


@dataclass(frozen=True)
class CompatibilityResult:
    device: str
    status: str
    required_bytes: int
    budget_bytes: int
    remaining_bytes: int

def require_positive_int(
    summary: dict[str, Any],
    key: str,
) -> int:

    value = summary.get(key)

    if type(value) is not int or value <= 0:
        raise ValueError(
            f"Missing or invalid model metadata: {key}"
        )

    return value


def estimate_memory(
    summary: dict[str, Any],
    context_length: int,
    overhead_bytes: int = GIB,
) -> MemoryEstimate:

    if context_length <= 0:
        raise ValueError(
            "Context length must be positive."
        )

    if overhead_bytes < 0:
        raise ValueError(
            "Memory overhead cannot be negative."
        )

    architecture = summary.get("architecture")

    if architecture != "qwen35":
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    max_context = require_positive_int(
        summary, "context_length"
    )

    if context_length > max_context:
        raise ValueError(
            "Requested context exceeds model context length."
        )

    layers = require_positive_int(
        summary, "layer_count"
    )

    interval = require_positive_int(
        summary, "full_attention_interval"
    )

    if interval > layers:
        raise ValueError(
            "Invalid full attention interval."
        )

    attention_layers = layers // interval

    recurrent_layers = layers - attention_layers

    kv_heads = require_positive_int(
        summary, "kv_heads"
    )

    key_length = require_positive_int(
        summary, "key_length"
    )

    value_length = require_positive_int(
        summary, "value_length"
    )

    # FP16 key and value caches
    kv_cache_bytes = (
        attention_layers
        * context_length
        * kv_heads
        * (key_length + value_length)
        * 2
    )

    # Recurrent state dimensions
    conv_kernel = require_positive_int(
        summary, "ssm_conv_kernel"
    )

    state_size = require_positive_int(
        summary, "ssm_state_size"
    )

    groups = require_positive_int(
        summary, "ssm_group_count"
    )

    inner_size = require_positive_int(
        summary, "ssm_inner_size"
    )

    convolution_elements = (
        (conv_kernel - 1)
        * (inner_size + 2 * groups * state_size)
    )

    state_elements = state_size * inner_size

    # FP32 recurrent state for one sequence
    recurrent_state_bytes = (
        recurrent_layers
        * (convolution_elements + state_elements)
        * 4
    )

    return MemoryEstimate(
        context_length=context_length,
        attention_layers=attention_layers,
        recurrent_layers=recurrent_layers,

        weights_bytes=require_positive_int(
            summary, "tensor_data_bytes"
        ),

        kv_cache_bytes=kv_cache_bytes,

        recurrent_state_bytes=recurrent_state_bytes,

        overhead_bytes=overhead_bytes,
    )

def get_memory_budgets(
    system: SystemInfo,
    system_reserve: int = GIB,
    gpu_reserve: int = 512 * MIB,
) -> list[MemoryBudget]:

    if system_reserve < 0 or gpu_reserve < 0:
        raise ValueError(
            "Memory reserves cannot be negative."
        )

    available_ram = system.memory.available_bytes

    cpu_budget = max(
        0,
        available_ram - system_reserve,
    )

    budgets = [
        MemoryBudget(
            device="CPU",
            available_bytes=available_ram,
            reserve_bytes=system_reserve,
            usable_bytes=cpu_budget,
        )
    ]

    for gpu in system.gpu.devices:

        capabilities = gpu.capabilities

        if capabilities is None:
            continue

        # Initially support only unified-memory GPUs.
        if capabilities.unified_memory is not True:
            continue

        available_gpu = gpu.available_memory_bytes

        usable_gpu = max(
            0,
            available_gpu - gpu_reserve,
        )

        # Avoid counting shared memory twice.
        usable_memory = min(
            cpu_budget,
            usable_gpu,
        )

        available_memory = min(
            available_ram,
            available_gpu,
        )

        budgets.append(
            MemoryBudget(
                device=gpu.device_id,
                available_bytes=available_memory,
                reserve_bytes=(
                    available_memory - usable_memory
                ),
                usable_bytes=usable_memory,
            )
        )

    return budgets

def assess_compatibility(
    estimate: MemoryEstimate,
    budget: MemoryBudget,
) -> CompatibilityResult:

    remaining = (
        budget.usable_bytes
        - estimate.total_bytes
    )

    if remaining < 0:
        status = "exceeds_budget"

    elif remaining < 512 * MIB:
        status = "tight_budget"

    else:
        status = "within_estimated_budget"

    return CompatibilityResult(
        device=budget.device,
        status=status,

        required_bytes=estimate.total_bytes,

        budget_bytes=budget.usable_bytes,

        remaining_bytes=remaining,
    )

def main() -> None:
    import argparse
    import json

    from dataclasses import asdict
    from pathlib import Path

    from ai_runtime.hardware.system import detect_system

    from ai_runtime.models.registry import (
        get_registered_summary,
    )

    parser = argparse.ArgumentParser(
        description="AI Runtime memory planner"
    )

    parser.add_argument(
        "model",
        type=Path,
    )

    parser.add_argument(
        "--context",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--overhead-mib",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--system-reserve-mib",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--gpu-reserve-mib",
        type=int,
        default=512,
    )

    args = parser.parse_args()

    try:
        summary = get_registered_summary(args.model)

        estimate = estimate_memory(
            summary=summary,
            context_length=args.context,
            overhead_bytes=args.overhead_mib * MIB,
        )

        system = detect_system()

        budgets = get_memory_budgets(
            system=system,
            system_reserve=(
                args.system_reserve_mib * MIB
            ),
            gpu_reserve=(
                args.gpu_reserve_mib * MIB
            ),
        )

        results = [
            assess_compatibility(estimate, budget)
            for budget in budgets
        ]

    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )

    output = {
        "model": summary["name"],
        "architecture": summary["architecture"],

        "estimate": {
            **asdict(estimate),
            "total_bytes": estimate.total_bytes,
            "total_gib": round(
                estimate.total_bytes / GIB, 3
            ),
        },

        "budgets": [
            asdict(budget)
            for budget in budgets
        ],

        "compatibility": [
            asdict(result)
            for result in results
        ],
    }

    print(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()