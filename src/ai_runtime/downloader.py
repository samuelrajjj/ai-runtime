import hashlib
from pathlib import Path
from urllib.request import Request, urlopen


CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def verify_file(
    path: Path,
    expected_sha256: str,
) -> bool:
    if not path.is_file():
        return False

    return (
        sha256_file(path).lower()
        == expected_sha256.lower()
    )


def download_file(
    url: str,
    destination: Path,
    expected_sha256: str,
) -> Path:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Reuse a verified cached file
    if destination.exists():
        print(f"Verifying cache: {destination.name}")

        if verify_file(destination, expected_sha256):
            print("Cache valid. Skipping download.")
            return destination

        print("Cache corrupted. Downloading again.")

    # Download into a temporary file
    temporary = destination.with_name(
        destination.name + ".part"
    )

    request = Request(
        url,
        headers={"User-Agent": "ai-runtime/0.1.0"},
    )

    print(f"Downloading {destination.name}...")

    downloaded = 0

    try:
        with (
            urlopen(request, timeout=60) as response,
            temporary.open("wb") as file,
        ):
            total = int(
                response.headers.get("Content-Length") or 0
            )

            while chunk := response.read(CHUNK_SIZE):
                file.write(chunk)
                downloaded += len(chunk)

                downloaded_mb = downloaded / (1024 ** 2)

                if total:
                    percentage = downloaded / total * 100

                    print(
                        f"\r{percentage:6.2f}% "
                        f"({downloaded_mb:.2f} MiB)",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\r{downloaded_mb:.2f} MiB",
                        end="",
                        flush=True,
                    )

        print()

        # Verify before publishing the file
        print("Verifying SHA256...")

        actual_sha256 = sha256_file(temporary)

        if actual_sha256.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"Checksum mismatch: {destination.name}\n"
                f"Expected: {expected_sha256}\n"
                f"Actual:   {actual_sha256}\n"
                f"Size:     {temporary.stat().st_size} bytes"
            )

        # Replace destination only after verification
        temporary.replace(destination)

    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    print("Download verified successfully.")

    return destination