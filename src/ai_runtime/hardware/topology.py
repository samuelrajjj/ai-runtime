import platform
import re
import struct

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CPUCore:
    group: int
    core_id: int
    logical_cpus: tuple[int, ...]
    efficiency_class: int | None = None


@dataclass(frozen=True)
class CPUCache:
    level: int
    type: str
    size_bytes: int
    line_size_bytes: int
    shared_cpus: tuple[int, ...]


@dataclass(frozen=True)
class CPUTopology:
    source: str
    family: int | None
    model: int | None
    stepping: int | None

    cores: list[CPUCore]
    caches: list[CPUCache]

    instruction_sets: dict[str, bool | None]

    @property
    def smt_detected(self) -> bool | None:
        if not self.cores:
            return None

        return any(
            len(core.logical_cpus) > 1
            for core in self.cores
        )

    @property
    def efficiency_classes(self) -> list[int]:
        return sorted({
            core.efficiency_class
            for core in self.cores
            if core.efficiency_class is not None
        })
    

def parse_cpu_list(value: str) -> tuple[int, ...]:
    cpus = set()

    for part in value.strip().split(","):
        part = part.strip()

        if not part:
            continue

        if "-" in part:
            start, end = map(int, part.split("-", 1))

            if start < 0 or end < start:
                raise ValueError(
                    f"Invalid CPU range: {part}"
                )

            cpus.update(range(start, end + 1))

        else:
            cpu = int(part)

            if cpu < 0:
                raise ValueError("Invalid CPU number.")

            cpus.add(cpu)

    return tuple(sorted(cpus))

def read_linux_cpuinfo() -> list[dict[str, str]]:
    content = Path("/proc/cpuinfo").read_text(
        encoding="utf-8"
    )

    processors = []

    for block in content.strip().split("\n\n"):
        data = {}

        for line in block.splitlines():
            key, separator, value = line.partition(":")

            if separator:
                data[key.strip()] = value.strip()

        if data:
            processors.append(data)

    return processors


def optional_int(value: str | None) -> int | None:
    if value is None:
        return None

    try:
        return int(value)
    except ValueError:
        return None
    
INSTRUCTION_FLAGS = {
    "sse": "sse",
    "sse2": "sse2",
    "sse3": "pni",
    "ssse3": "ssse3",
    "sse4_1": "sse4_1",
    "sse4_2": "sse4_2",
    "avx": "avx",
    "avx2": "avx2",
    "avx512f": "avx512f",
    "avx512_vnni": "avx512_vnni",
    "avx512_bf16": "avx512_bf16",
    "avx_vnni": "avx_vnni",
    "fma": "fma",
    "f16c": "f16c",
    "bmi1": "bmi1",
    "bmi2": "bmi2",
    "amx_tile": "amx_tile",
    "amx_int8": "amx_int8",
    "amx_bf16": "amx_bf16",
}


def detect_linux_instructions(
    processors: list[dict[str, str]],
) -> dict[str, bool | None]:

    if not processors or any(
        "flags" not in cpu
        for cpu in processors
    ):
        return dict.fromkeys(INSTRUCTION_FLAGS, None)

    flags = [
        set(cpu["flags"].split())
        for cpu in processors
    ]

    common_flags = set.intersection(*flags)

    return {
        name: flag in common_flags
        for name, flag in INSTRUCTION_FLAGS.items()
    }

CPU_SYSFS = Path("/sys/devices/system/cpu")


def get_online_cpus() -> tuple[int, ...]:
    return parse_cpu_list(
        (CPU_SYSFS / "online").read_text()
    )


def detect_linux_cores() -> list[CPUCore]:
    groups = {}

    for cpu_id in get_online_cpus():
        directory = (
            CPU_SYSFS
            / f"cpu{cpu_id}"
            / "topology"
        )

        package_id = int(
            (directory / "physical_package_id")
            .read_text()
        )

        core_id = int(
            (directory / "core_id").read_text()
        )

        sibling_file = (
            directory / "core_cpus_list"
        )

        if not sibling_file.exists():
            sibling_file = (
                directory / "thread_siblings_list"
            )

        siblings = parse_cpu_list(
            sibling_file.read_text()
        )

        # Sibling groups identify physical cores.
        key = (package_id, siblings)

        if key not in groups:
            groups[key] = CPUCore(
                group=package_id,
                core_id=core_id,
                logical_cpus=siblings,
            )

    return sorted(
        groups.values(),
        key=lambda core: (
            core.group,
            core.logical_cpus,
        ),
    )

def parse_cache_size(value: str) -> int:
    match = re.fullmatch(
        r"(\d+)\s*([KMG]?)",
        value.strip().upper(),
    )

    if match is None:
        raise ValueError(
            f"Invalid cache size: {value}"
        )

    amount = int(match.group(1))

    multiplier = {
        "": 1,
        "K": 1024,
        "M": 1024 ** 2,
        "G": 1024 ** 3,
    }[match.group(2)]

    return amount * multiplier


def detect_linux_caches() -> list[CPUCache]:
    caches = {}

    for cpu_id in get_online_cpus():
        directory = (
            CPU_SYSFS
            / f"cpu{cpu_id}"
            / "cache"
        )

        for index in directory.glob("index*"):
            level = int(
                (index / "level").read_text()
            )

            cache_type = (
                index / "type"
            ).read_text().strip()

            size = parse_cache_size(
                (index / "size").read_text()
            )

            shared = parse_cpu_list(
                (index / "shared_cpu_list").read_text()
            )

            line_size = int(
                (index / "coherency_line_size")
                .read_text()
            )

            key = (level, cache_type, shared)

            caches[key] = CPUCache(
                level=level,
                type=cache_type,
                size_bytes=size,
                line_size_bytes=line_size,
                shared_cpus=shared,
            )

    return sorted(
        caches.values(),
        key=lambda cache: (
            cache.level,
            cache.type,
            cache.shared_cpus,
        ),
    )

def detect_linux_topology() -> CPUTopology:
    processors = read_linux_cpuinfo()

    first = processors[0] if processors else {}

    return CPUTopology(
        source="linux-sysfs",

        family=optional_int(
            first.get("cpu family")
        ),

        model=optional_int(
            first.get("model")
        ),

        stepping=optional_int(
            first.get("stepping")
        ),

        cores=detect_linux_cores(),
        caches=detect_linux_caches(),

        instruction_sets=detect_linux_instructions(
            processors
        ),
    )

def detect_windows_instructions() -> dict[
    str, bool | None
]:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")

    check = kernel32.IsProcessorFeaturePresent

    check.argtypes = [ctypes.c_uint32]
    check.restype = ctypes.c_int

    feature_ids = {
        "sse": 6,
        "sse2": 10,
        "sse3": 13,
        "ssse3": 36,
        "sse4_1": 37,
        "sse4_2": 38,
        "avx": 39,
        "avx2": 40,
        "avx512f": 41,
    }

    features = dict.fromkeys(
        INSTRUCTION_FLAGS,
        None,
    )

    for name, feature_id in feature_ids.items():
        features[name] = bool(check(feature_id))

    return features

def parse_windows_cpu_sets(
    data: bytes,
) -> list[CPUCore]:

    groups = {}
    offset = 0

    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError(
                "Incomplete CPU Set header."
            )

        size, record_type = struct.unpack_from(
            "<II",
            data,
            offset,
        )

        if size < 8 or offset + size > len(data):
            raise ValueError(
                "Invalid CPU Set record size."
            )

        # CpuSetInformation = 0
        if record_type == 0:
            if size < 20:
                raise ValueError(
                    "Incomplete CPU Set record."
                )

            (
                cpu_set_id,
                group,
                logical_index,
                core_index,
                cache_index,
                numa_index,
                efficiency,
                flags,
            ) = struct.unpack_from(
                "<IHBBBBBB",
                data,
                offset + 8,
            )

            key = (group, core_index)

            if key not in groups:
                groups[key] = {
                    "cpus": [],
                    "efficiency": efficiency,
                }

            groups[key]["cpus"].append(
                logical_index
            )

        offset += size

    return [
        CPUCore(
            group=group,
            core_id=core_index,
            logical_cpus=tuple(
                sorted(set(entry["cpus"]))
            ),
            efficiency_class=entry["efficiency"],
        )

        for (group, core_index), entry
        in sorted(groups.items())
    ]

def detect_windows_cores() -> list[CPUCore]:
    import ctypes

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL(
        "kernel32",
        use_last_error=True,
    )

    query = kernel32.GetSystemCpuSetInformation

    query.argtypes = [
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.POINTER(wintypes.ULONG),
        wintypes.HANDLE,
        wintypes.ULONG,
    ]

    query.restype = wintypes.BOOL

    required = wintypes.ULONG(0)

    success = query(
        None,
        0,
        ctypes.byref(required),
        None,
        0,
    )

    if not success:
        error = ctypes.get_last_error()

        # ERROR_INSUFFICIENT_BUFFER
        if error != 122:
            raise ctypes.WinError(error)

    if required.value == 0:
        return []

    for _ in range(3):
        buffer = ctypes.create_string_buffer(
            required.value
        )

        success = query(
            buffer,
            len(buffer),
            ctypes.byref(required),
            None,
            0,
        )

        if success:
            return parse_windows_cpu_sets(
                buffer.raw[:required.value]
            )

        error = ctypes.get_last_error()

        if error != 122:
            raise ctypes.WinError(error)

    raise RuntimeError(
        "CPU Set information changed repeatedly."
    )

def detect_windows_topology() -> CPUTopology:
    return CPUTopology(
        source="windows-cpu-sets",
        family=None,
        model=None,
        stepping=None,
        cores=detect_windows_cores(),
        caches=[],
        instruction_sets=detect_windows_instructions(),
    )


def detect_cpu_topology() -> CPUTopology:
    match platform.system():
        case "Linux":
            return detect_linux_topology()

        case "Windows":
            return detect_windows_topology()

        case _:
            raise RuntimeError(
                "Unsupported CPU topology platform."
            )