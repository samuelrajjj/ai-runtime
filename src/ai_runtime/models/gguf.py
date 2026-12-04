import math
import struct

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO, Any


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


SCALAR_FORMATS = {
    GGUFValueType.UINT8: "B",
    GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H",
    GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I",
    GGUFValueType.INT32: "i",
    GGUFValueType.FLOAT32: "f",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "Q",
    GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT64: "d",
}


@dataclass(frozen=True)
class GGUFHeader:
    version: int
    tensor_count: int
    metadata_count: int


@dataclass(frozen=True)
class GGUFArrayInfo:
    element_type: GGUFValueType
    count: int


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    dimensions: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def parameter_count(self) -> int:
        return math.prod(self.dimensions)


@dataclass
class GGUFModel:
    path: Path
    file_size: int
    header: GGUFHeader
    metadata: dict[str, Any]
    tensors: list[GGUFTensor]
    tensor_data_offset: int

    @property
    def parameter_count(self) -> int:
        return sum(
            tensor.parameter_count
            for tensor in self.tensors
        )
    
class BinaryReader:
    def __init__(
        self,
        file: BinaryIO,
        file_size: int,
    ):
        self.file = file
        self.file_size = file_size

    def tell(self) -> int:
        return self.file.tell()

    def remaining(self) -> int:
        return self.file_size - self.tell()

    def read(self, size: int) -> bytes:
        if size < 0 or size > self.remaining():
            raise ValueError(
                "Unexpected end of GGUF file."
            )

        data = self.file.read(size)

        if len(data) != size:
            raise ValueError(
                "Incomplete binary read."
            )

        return data

    def unpack(self, fmt: str):
        fmt = "<" + fmt

        size = struct.calcsize(fmt)

        return struct.unpack(
            fmt,
            self.read(size),
        )[0]

    def skip(self, size: int) -> None:
        if size < 0 or size > self.remaining():
            raise ValueError(
                "Invalid GGUF skip length."
            )

        self.file.seek(size, 1)

    def read_string(self) -> str:
        length = self.unpack("Q")

        # Prevent unreasonable allocations
        if length > 64 * 1024 * 1024:
            raise ValueError(
                "GGUF string exceeds supported size."
            )

        return self.read(length).decode("utf-8")

    def skip_string(self) -> None:
        length = self.unpack("Q")
        self.skip(length)


def read_header(
    reader: BinaryReader,
) -> GGUFHeader:

    magic = reader.read(4)

    if magic != b"GGUF":
        raise ValueError(
            "Invalid GGUF magic number."
        )

    version = reader.unpack("I")

    if version not in (2, 3):
        raise ValueError(
            f"Unsupported GGUF version or byte order: "
            f"{version}"
        )

    tensor_count = reader.unpack("Q")
    metadata_count = reader.unpack("Q")

    # Basic sanity limits for our inspector
    if tensor_count > 1_000_000:
        raise ValueError(
            "Unreasonable GGUF tensor count."
        )

    if metadata_count > 1_000_000:
        raise ValueError(
            "Unreasonable GGUF metadata count."
        )

    return GGUFHeader(
        version=version,
        tensor_count=tensor_count,
        metadata_count=metadata_count,
    )


def read_value_type(
    reader: BinaryReader,
) -> GGUFValueType:

    type_id = reader.unpack("I")

    try:
        return GGUFValueType(type_id)

    except ValueError as exc:
        raise ValueError(
            f"Unknown GGUF metadata type: {type_id}"
        ) from exc
    
def read_value(
    reader: BinaryReader,
    value_type: GGUFValueType,
):
    # Numeric and boolean types
    if value_type in SCALAR_FORMATS:
        return reader.unpack(
            SCALAR_FORMATS[value_type]
        )

    # Strings
    if value_type == GGUFValueType.STRING:
        return reader.read_string()

    # Arrays
    if value_type == GGUFValueType.ARRAY:
        element_type = read_value_type(reader)
        count = reader.unpack("Q")

        if count > 10_000_000:
            raise ValueError(
                "GGUF array exceeds supported size."
            )

        # Numeric arrays have fixed-size elements
        if element_type in SCALAR_FORMATS:
            element_size = struct.calcsize(
                "<" + SCALAR_FORMATS[element_type]
            )

            reader.skip(count * element_size)

        # String arrays have variable-length elements
        elif element_type == GGUFValueType.STRING:
            if count > reader.remaining() // 8:
                raise ValueError(
                    "Invalid GGUF string array."
                )

            for _ in range(count):
                reader.skip_string()

        else:
            raise ValueError(
                f"Unsupported array element type: "
                f"{element_type}"
            )

        return GGUFArrayInfo(
            element_type=element_type,
            count=count,
        )

    raise ValueError(
        f"Unsupported GGUF value type: {value_type}"
    )

def read_metadata(
    reader: BinaryReader,
    count: int,
) -> dict[str, Any]:

    metadata = {}

    for _ in range(count):
        key = reader.read_string()

        if key in metadata:
            raise ValueError(
                f"Duplicate metadata key: {key}"
            )

        value_type = read_value_type(reader)

        metadata[key] = read_value(
            reader,
            value_type,
        )

    return metadata

def read_tensor(
    reader: BinaryReader,
) -> GGUFTensor:

    name = reader.read_string()

    dimension_count = reader.unpack("I")

    if not 1 <= dimension_count <= 4:
        raise ValueError(
            f"Unsupported tensor dimensions: "
            f"{dimension_count}"
        )

    dimensions = tuple(
        reader.unpack("Q")
        for _ in range(dimension_count)
    )

    if any(dimension == 0 for dimension in dimensions):
        raise ValueError(
            f"Invalid tensor dimensions: {name}"
        )

    type_id = reader.unpack("I")

    offset = reader.unpack("Q")

    return GGUFTensor(
        name=name,
        dimensions=dimensions,
        type_id=type_id,
        offset=offset,
    )

def inspect_gguf(path: Path) -> GGUFModel:
    path = path.expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    file_size = path.stat().st_size

    with path.open("rb") as file:
        reader = BinaryReader(
            file=file,
            file_size=file_size,
        )

        header = read_header(reader)

        metadata = read_metadata(
            reader,
            header.metadata_count,
        )

        tensors = [
            read_tensor(reader)
            for _ in range(header.tensor_count)
        ]

        alignment = metadata.get(
            "general.alignment",
            32,
        )

        if (
            not isinstance(alignment, int)
            or isinstance(alignment, bool)
            or alignment <= 0
            or alignment % 8 != 0
        ):
            raise ValueError(
                "Invalid GGUF alignment."
            )

        position = reader.tell()

        tensor_data_offset = (
            (position + alignment - 1)
            // alignment
            * alignment
        )

        if tensor_data_offset > file_size:
            raise ValueError(
                "Invalid tensor data offset."
            )

        data_size = file_size - tensor_data_offset

        for tensor in tensors:
            if (
                tensor.offset >= data_size
                or tensor.offset % alignment != 0
            ):
                raise ValueError(
                    f"Invalid tensor offset: {tensor.name}"
                )

    return GGUFModel(
        path=path,
        file_size=file_size,
        header=header,
        metadata=metadata,
        tensors=tensors,
        tensor_data_offset=tensor_data_offset,
    )

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}


def tensor_type_name(type_id: int) -> str:
    return GGML_TYPE_NAMES.get(
        type_id,
        f"UNKNOWN_{type_id}",
    )

def summarize_model(
    model: GGUFModel,
) -> dict[str, Any]:

    metadata = model.metadata

    architecture = metadata.get(
        "general.architecture",
        "unknown",
    )

    prefix = f"{architecture}."

    tensor_types = Counter(
        tensor_type_name(tensor.type_id)
        for tensor in model.tensors
    )

    parameters_by_type = Counter()

    for tensor in model.tensors:
        name = tensor_type_name(tensor.type_id)

        parameters_by_type[name] += (
            tensor.parameter_count
        )

    vocabulary = metadata.get(
        "tokenizer.ggml.tokens"
    )

    return {
        "name": metadata.get("general.name"),
        "architecture": architecture,
        "gguf_version": model.header.version,

        "file_size_bytes": model.file_size,

        "file_type": metadata.get(
            "general.file_type"
        ),

        "quantization_version": metadata.get(
            "general.quantization_version"
        ),

        "parameter_count": model.parameter_count,
        "tensor_count": model.header.tensor_count,
        "metadata_count": model.header.metadata_count,

        "context_length": metadata.get(
            prefix + "context_length"
        ),

        "embedding_length": metadata.get(
            prefix + "embedding_length"
        ),

        "layer_count": metadata.get(
            prefix + "block_count"
        ),

        "feed_forward_length": metadata.get(
            prefix + "feed_forward_length"
        ),

        "attention_heads": metadata.get(
            prefix + "attention.head_count"
        ),

        "kv_heads": metadata.get(
            prefix + "attention.head_count_kv"
        ),

        "vocabulary_size": (
            vocabulary.count
            if isinstance(vocabulary, GGUFArrayInfo)
            else None
        ),

        "tensor_data_offset": model.tensor_data_offset,

        "tensor_data_bytes": (
            model.file_size - model.tensor_data_offset
        ),

        "tensor_types": dict(tensor_types),

        "parameters_by_type": dict(
            parameters_by_type
        ),

        "key_length": metadata.get(
            prefix + "attention.key_length"
        ),

        "value_length": metadata.get(
            prefix + "attention.value_length"
        ),

        "full_attention_interval": metadata.get(
            prefix + "full_attention_interval"
        ),

        "ssm_conv_kernel": metadata.get(
            prefix + "ssm.conv_kernel"
        ),

        "ssm_state_size": metadata.get(
            prefix + "ssm.state_size"
        ),

        "ssm_group_count": metadata.get(
            prefix + "ssm.group_count"
        ),

        "ssm_time_step_rank": metadata.get(
            prefix + "ssm.time_step_rank"
        ),

        "ssm_inner_size": metadata.get(
            prefix + "ssm.inner_size"
        ),

        "license": metadata.get("general.license"),

        "quantized_by": metadata.get(
            "general.quantized_by"
        ),
    }

def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="GGUF model inspector"
    )

    parser.add_argument(
        "path",
        type=Path,
    )

    parser.add_argument(
        "--metadata",
        action="store_true",
    )

    parser.add_argument(
        "--tensors",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        model = inspect_gguf(args.path)

    except (ValueError, OSError) as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )

    summary = summarize_model(model)

    print(json.dumps(summary, indent=4))

    if args.metadata:
        print("\nMetadata:")
        print("-" * 60)

        for key, value in model.metadata.items():
            print(f"{key}: {value}")

    if args.tensors:
        print("\nTensors:")
        print("-" * 60)

        for tensor in model.tensors:
            print(
                f"{tensor.name:<55} "
                f"{str(tensor.dimensions):<25} "
                f"{tensor_type_name(tensor.type_id):<12} "
                f"{tensor.parameter_count:>12,}"
            )


if __name__ == "__main__":
    main()