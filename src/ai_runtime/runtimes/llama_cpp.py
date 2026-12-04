import platform
from dataclasses import dataclass


LLAMA_VERSION = "b12977"

RELEASE_BASE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download"
)


@dataclass(frozen=True)
class ReleaseAsset:
    version: str
    filename: str
    url: str


def get_release_asset() -> ReleaseAsset:
    system = platform.system().lower()
    machine = platform.machine().lower()

    # Normalize architecture
    if machine in ("x86_64", "amd64"):
        arch = "x64"
    else:
        raise RuntimeError(
            f"Unsupported architecture: {machine}"
        )

    # Select platform-specific archive
    match system:
        case "linux":
            filename = (
                f"llama-{LLAMA_VERSION}"
                f"-bin-ubuntu-vulkan-{arch}.tar.gz"
            )

        case "windows":
            filename = (
                f"llama-{LLAMA_VERSION}"
                f"-bin-win-vulkan-{arch}.zip"
            )

        case _:
            raise RuntimeError(
                f"Unsupported operating system: {system}"
            )

    return ReleaseAsset(
        version=LLAMA_VERSION,
        filename=filename,
        url=f"{RELEASE_BASE_URL}/{LLAMA_VERSION}/{filename}",
    )