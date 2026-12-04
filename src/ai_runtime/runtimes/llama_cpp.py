import json
import platform
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ai_runtime.downloader import (
    download_file,
    sha256_file,
)

from ai_runtime.paths import (
    DOWNLOAD_DIR,
    LLAMA_CPP_DIR,
)


LLAMA_VERSION = "b12977"
LLAMA_COMMIT = "1579b0254"

RELEASE_BASE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download"
)


@dataclass(frozen=True)
class ReleaseAsset:
    version: str
    filename: str
    url: str
    sha256: str


def get_release_asset() -> ReleaseAsset:
    system = platform.system().lower()
    machine = platform.machine().lower()

    if machine not in ("x86_64", "amd64"):
        raise RuntimeError(
            f"Unsupported architecture: {machine}"
        )

    match system:
        case "linux":
            filename = (
                f"llama-{LLAMA_VERSION}"
                "-bin-ubuntu-vulkan-x64.tar.gz"
            )

            sha256 = (
                "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a"
            )

        case "windows":
            filename = (
                f"llama-{LLAMA_VERSION}"
                "-bin-win-vulkan-x64.zip"
            )

            sha256 = (
                "7eb25d19b6279242eadcd6bca45a1ffb"
                "2660b7de7fe074014ae6e2dc739c511f"
            )

        case _:
            raise RuntimeError(
                f"Unsupported operating system: {system}"
            )

    return ReleaseAsset(
        version=LLAMA_VERSION,
        filename=filename,
        url=(
            f"{RELEASE_BASE_URL}/"
            f"{LLAMA_VERSION}/{filename}"
        ),
        sha256=sha256,
    )


def extract_archive(
    archive: Path,
    destination: Path,
) -> None:

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Extracting {archive.name}...")

    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as file:
            file.extractall(
                path=destination,
                filter="data",
            )

    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as file:

            for member in file.infolist():
                name = member.filename
                path = PurePosixPath(name)

                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in name
                    or ":" in name
                ):
                    raise RuntimeError(
                        f"Unsafe archive path: {name}"
                    )

                # Reject symbolic links in ZIP archives
                mode = member.external_attr >> 16

                if (mode & 0o170000) == 0o120000:
                    raise RuntimeError(
                        f"Unexpected symbolic link: {name}"
                    )

            file.extractall(destination)

    else:
        raise RuntimeError(
            f"Unsupported archive format: {archive.name}"
        )

    print("Extraction complete.")

def find_executable(
    directory: Path,
    name: str,
) -> Path:

    if platform.system() == "Windows":
        name += ".exe"

    matches = [
        path
        for path in directory.rglob(name)
        if path.is_file()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one executable: {name}, "
            f"found {len(matches)}"
        )

    return matches[0]

def verify_runtime(directory: Path) -> Path:
    cli = find_executable(directory, "llama-cli")

    find_executable(directory, "llama-server")
    find_executable(directory, "llama-bench")

    result = subprocess.run(
        [str(cli.resolve()), "--version"],
        cwd=cli.parent,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    output = result.stdout + result.stderr

    if LLAMA_COMMIT not in output:
        raise RuntimeError(
            "Unexpected llama.cpp version:\n"
            f"{output}"
        )

    return cli


RECEIPT_NAME = ".install.json"


def collect_file_hashes(
    directory: Path,
) -> dict[str, str]:

    files = {}

    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(
            directory
        ).as_posix()

        if relative == RECEIPT_NAME:
            continue

        if path.is_symlink():
            files[relative] = (
                f"symlink:{path.readlink()}"
            )

        elif path.is_file():
            files[relative] = sha256_file(path)

    return files


def write_installation_receipt(
    directory: Path,
    asset: ReleaseAsset,
) -> None:

    receipt = {
        "version": asset.version,
        "archive": asset.filename,
        "archive_sha256": asset.sha256,
        "files": collect_file_hashes(directory),
    }

    path = directory / RECEIPT_NAME

    path.write_text(
        json.dumps(receipt, indent=2),
        encoding="utf-8",
    )


def is_installation_valid(
    directory: Path,
    asset: ReleaseAsset,
) -> bool:

    receipt_path = directory / RECEIPT_NAME

    if not receipt_path.is_file():
        return False

    try:
        receipt = json.loads(
            receipt_path.read_text(encoding="utf-8")
        )

        return (
            receipt["version"] == asset.version
            and receipt["archive"] == asset.filename
            and receipt["archive_sha256"] == asset.sha256
            and receipt["files"]
            == collect_file_hashes(directory)
        )

    except (OSError, ValueError, KeyError, TypeError):
        return False

def ensure_llama_cpp() -> Path:
    asset = get_release_asset()

    install_dir = (
        LLAMA_CPP_DIR
        / asset.version
        / "vulkan"
    )

    archive = DOWNLOAD_DIR / asset.filename

    # Level 1: Check installed runtime
    if is_installation_valid(install_dir, asset):
        print("llama.cpp installation already verified.")
        print("Skipping installation.")

        return verify_runtime(install_dir)

    print("llama.cpp installation missing or invalid.")

    # Level 2: Check or download archive
    archive = download_file(
        url=asset.url,
        destination=archive,
        expected_sha256=asset.sha256,
    )

    install_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Extract and validate in a staging directory
    with tempfile.TemporaryDirectory(
        prefix=".llama-install-",
        dir=install_dir.parent,
    ) as temporary:

        staging = Path(temporary) / "runtime"

        extract_archive(archive, staging)

        verify_runtime(staging)

        write_installation_receipt(
            staging,
            asset,
        )

        # Replace old installation only after
        # the new installation has been verified
        if install_dir.exists():
            shutil.rmtree(install_dir)

        staging.rename(install_dir)

    print("llama.cpp installed successfully.")

    return find_executable(
        install_dir,
        "llama-cli",
    )