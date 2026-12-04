import math
import platform
import threading
import time

from dataclasses import dataclass

import psutil

from ai_runtime.monitoring.gpu import (
    GPUTelemetryProvider,
    GPUTelemetrySample,
    GPUTelemetrySummary,
    GPUAccumulator,
    discover_gpu_providers,
)

MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass(frozen=True)
class ResourceSample:
    timestamp: float

    process_cpu_seconds: float

    process_rss_bytes: int

    system_available_bytes: int

    per_cpu_percent: tuple[float, ...]

    swap_in_bytes: int | None
    swap_out_bytes: int | None

    gpu_samples: tuple[GPUTelemetrySample, ...] = ()


@dataclass(frozen=True)
class ResourceSummary:
    sample_count: int
    elapsed_seconds: float

    average_process_cpu_percent: float | None

    initial_rss_bytes: int
    final_rss_bytes: int
    peak_rss_bytes: int

    minimum_available_ram_bytes: int

    peak_per_cpu_percent: tuple[float, ...]

    swap_in_bytes: int | None
    swap_out_bytes: int | None

    gpu_summaries: tuple[GPUTelemetrySummary, ...] = ()

    initial_available_ram_bytes: int | None = None

def collect_sample(
    process: psutil.Process,
    sample_per_cpu: bool = True,
    gpu_providers: tuple[
        GPUTelemetryProvider, ...
    ] = (),
) -> ResourceSample:

    if not process.is_running():
        raise psutil.NoSuchProcess(process.pid)

    with process.oneshot():
        cpu = process.cpu_times()
        memory = process.memory_info()

    system_memory = psutil.virtual_memory()

    per_cpu = (
        tuple(psutil.cpu_percent(percpu=True))
        if sample_per_cpu
        else ()
    )

    swap_in = None
    swap_out = None

    # Windows does not expose equivalent swap
    # traffic counters through this interface.
    if platform.system() == "Linux":
        swap = psutil.swap_memory()

        swap_in = swap.sin
        swap_out = swap.sout

    return ResourceSample(
        timestamp=time.monotonic(),

        process_cpu_seconds=(
            cpu.user + cpu.system
        ),

        process_rss_bytes=memory.rss,

        system_available_bytes=(
            system_memory.available
        ),

        per_cpu_percent=per_cpu,

        swap_in_bytes=swap_in,
        swap_out_bytes=swap_out,

        gpu_samples=tuple(
            provider.sample()
            for provider in gpu_providers
        ),
    )

def calculate_cpu_utilization(
    first: ResourceSample,
    last: ResourceSample,
) -> float | None:

    elapsed = (
        last.timestamp - first.timestamp
    )

    cpu_seconds = (
        last.process_cpu_seconds
        - first.process_cpu_seconds
    )

    if elapsed <= 0 or cpu_seconds < 0:
        return None

    return cpu_seconds / elapsed * 100


def counter_difference(
    first: int | None,
    last: int | None,
) -> int | None:

    if first is None or last is None:
        return None

    if last < first:
        return None

    return last - first

class ResourceAccumulator:

    def __init__(self):
        self.first: ResourceSample | None = None
        self.last: ResourceSample | None = None

        self.sample_count = 0

        self.peak_rss = 0
        self.minimum_available_ram: int | None = None

        self.peak_per_cpu: list[float] = []

        self.gpu_accumulators: dict[
            str, GPUAccumulator
        ] = {}

    def add(self, sample: ResourceSample) -> None:

        if self.first is None:
            self.first = sample

        self.last = sample

        self.sample_count += 1

        self.peak_rss = max(
            self.peak_rss,
            sample.process_rss_bytes,
        )

        if self.minimum_available_ram is None:
            self.minimum_available_ram = (
                sample.system_available_bytes
            )

        else:
            self.minimum_available_ram = min(
                self.minimum_available_ram,
                sample.system_available_bytes,
            )

        for index, utilization in enumerate(
            sample.per_cpu_percent
        ):

            if index >= len(self.peak_per_cpu):
                self.peak_per_cpu.append(
                    utilization
                )

            else:
                self.peak_per_cpu[index] = max(
                    self.peak_per_cpu[index],
                    utilization,
                )

        for gpu_sample in sample.gpu_samples:

            device_id = gpu_sample.device_id

            if device_id not in self.gpu_accumulators:

                self.gpu_accumulators[device_id] = (
                    GPUAccumulator(device_id)
                )

            self.gpu_accumulators[
                device_id
            ].add(gpu_sample)

    def summarize(self) -> ResourceSummary | None:

        first = self.first
        last = self.last

        if first is None or last is None:
            return None

        return ResourceSummary(
            sample_count=self.sample_count,

            elapsed_seconds=(
                last.timestamp - first.timestamp
            ),

            average_process_cpu_percent=(
                calculate_cpu_utilization(
                    first, last
                )
            ),

            initial_rss_bytes=(
                first.process_rss_bytes
            ),

            final_rss_bytes=(
                last.process_rss_bytes
            ),

            peak_rss_bytes=self.peak_rss,

            minimum_available_ram_bytes=(
                self.minimum_available_ram
                if self.minimum_available_ram is not None
                else first.system_available_bytes
            ),

            peak_per_cpu_percent=tuple(
                self.peak_per_cpu
            ),

            swap_in_bytes=counter_difference(
                first.swap_in_bytes,
                last.swap_in_bytes,
            ),

            swap_out_bytes=counter_difference(
                first.swap_out_bytes,
                last.swap_out_bytes,
            ),

            gpu_summaries=tuple(
                accumulator.summarize()
                for accumulator
                in self.gpu_accumulators.values()
            ),

            initial_available_ram_bytes=(
                first.system_available_bytes
            ),
        )
    
class ResourceMonitor:

    def __init__(
        self,
        pid: int,
        interval: float = 0.25,
    ):

        if (
            not math.isfinite(interval)
            or interval <= 0
        ):
            raise ValueError(
                "Invalid sampling interval."
            )

        self.pid = pid
        self.interval = interval

        self._stop_event = threading.Event()
        self._ready_event = threading.Event()

        self._thread: threading.Thread | None = None

        self._accumulator = ResourceAccumulator()

        self.error: str | None = None

        self.summary: ResourceSummary | None = None

    def _run(self) -> None:

        try:
            process = psutil.Process(self.pid)

            gpu_providers = tuple(
                discover_gpu_providers()
            )

            # Initialize the per-CPU measurement
            # baseline in this monitoring thread.
            psutil.cpu_percent(percpu=True)

            first_sample = True

            while True:

                sample = collect_sample(
                    process,

                    sample_per_cpu=not first_sample,

                    gpu_providers=gpu_providers,
                )

                self._accumulator.add(sample)

                first_sample = False

                self._ready_event.set()

                if self._stop_event.is_set():
                    break

                self._stop_event.wait(
                    self.interval
                )

        except (psutil.Error, OSError) as exc:
            self.error = str(exc)

        finally:
            self._ready_event.set()

    def start(self) -> None:

        if self._thread is not None:
            raise RuntimeError(
                "Monitor has already been started."
            )

        self._thread = threading.Thread(
            target=self._run,
            name=f"resource-monitor-{self.pid}",
            daemon=True,
        )

        self._thread.start()

        # Wait until the initial sample completes.
        self._ready_event.wait()

    def stop(self) -> ResourceSummary | None:

        if self._thread is None:
            return None

        self._stop_event.set()

        self._thread.join()

        self.summary = (
            self._accumulator.summarize()
        )

        return self.summary

    def __enter__(self):
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.stop()

def print_resource_summary(
    summary: ResourceSummary | None,
) -> None:

    if summary is None:
        print("Resource measurements unavailable.")
        return

    cpu = summary.average_process_cpu_percent

    cpu_display = (
        f"{cpu:.1f}% ({cpu / 100:.2f} cores)"
        if cpu is not None
        else "N/A"
    )

    print("\nResource usage:")

    print(
        f"  Average CPU:    {cpu_display}"
    )

    print(
        f"  Initial RSS:    "
        f"{summary.initial_rss_bytes / MIB:.2f} MiB"
    )

    print(
        f"  Final RSS:      "
        f"{summary.final_rss_bytes / MIB:.2f} MiB"
    )

    print(
        f"  Peak RSS:       "
        f"{summary.peak_rss_bytes / MIB:.2f} MiB"
    )

    print(
        f"  Min avail RAM:  "
        f"{summary.minimum_available_ram_bytes / GIB:.2f} GiB"
    )

    if summary.swap_in_bytes is not None:
        print(
            f"  Swap in:        "
            f"{summary.swap_in_bytes / MIB:.2f} MiB"
        )

    if summary.swap_out_bytes is not None:
        print(
            f"  Swap out:       "
            f"{summary.swap_out_bytes / MIB:.2f} MiB"
        )

    print(
        f"  Samples:        {summary.sample_count}"
    )

    print(
        f"  Duration:       "
        f"{summary.elapsed_seconds:.2f}s"
    )

    if summary.initial_available_ram_bytes is not None:

        ram_drop = max(
            0,
            summary.initial_available_ram_bytes
            - summary.minimum_available_ram_bytes,
        )

        print(
            f"  Available RAM drop: "
            f"{ram_drop / MIB:.2f} MiB"
        )


    for gpu in summary.gpu_summaries:

        print(f"\nGPU: {gpu.device_id}")

        utilization = gpu.utilization_percent

        if utilization.average is not None:

            print(
                f"  Average GPU: "
                f"{utilization.average:.1f}%"
            )

            print(
                f"  Peak GPU:    "
                f"{utilization.peak}%"
            )

        else:
            print("  GPU utilization: N/A")

        memory = gpu.memory_busy_percent

        if memory.average is not None:

            print(
                f"  Memory activity: "
                f"{memory.average:.1f}%"
            )

        for name, metric in (
            ("VRAM", gpu.vram_used_bytes),
            ("GTT", gpu.gtt_used_bytes),
        ):

            if metric.peak is None:

                print(f"  {name}: N/A")
                continue

            print(
                f"  Initial {name}: "
                f"{metric.initial / MIB:.2f} MiB"
            )

            print(
                f"  Final {name}:   "
                f"{metric.final / MIB:.2f} MiB"
            )

            print(
                f"  Peak {name}:    "
                f"{metric.peak / MIB:.2f} MiB"
            )

            increase = max(
                0,
                metric.peak - metric.initial,
            )

            print(
                f"  {name} increase: "
                f"{increase / MIB:.2f} MiB"
            )