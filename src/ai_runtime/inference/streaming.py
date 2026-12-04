import json

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StreamResult:
    content: str
    first_text_seconds: float | None
    elapsed_seconds: float
    finish_reason: str | None
    timings: dict[str, Any]

def iter_sse_data(
    lines: Iterable[bytes],
) -> Iterator[str]:

    data_lines = []

    for raw_line in lines:
        line = raw_line.decode("utf-8")
        line = line.rstrip("\r\n")

        # Blank line completes an event.
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()

            continue

        # SSE comments and heartbeat messages.
        if line.startswith(":"):
            continue

        field, separator, value = line.partition(":")

        if separator and value.startswith(" "):
            value = value[1:]

        if field == "data":
            data_lines.append(value)

    if data_lines:
        raise RuntimeError(
            "Incomplete SSE event."
        )
    
def iter_chat_chunks(
    lines: Iterable[bytes],
) -> Iterator[dict[str, Any]]:

    for data in iter_sse_data(lines):

        if data == "[DONE]":
            return

        chunk = json.loads(data)

        if not isinstance(chunk, dict):
            raise ValueError(
                "Invalid chat stream chunk."
            )

        if "error" in chunk:
            raise RuntimeError(
                f"Inference error: {chunk['error']}"
            )

        yield chunk

    raise RuntimeError(
        "Stream ended before completion."
    )
