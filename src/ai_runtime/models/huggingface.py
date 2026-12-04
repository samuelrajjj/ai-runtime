import re

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import (
    HfApi,
    hf_hub_download,
    get_token,
)
from ai_runtime.config import load_settings
from huggingface_hub.utils import validate_repo_id

from ai_runtime.downloader import sha256_file


@dataclass(frozen=True)
class ModelFile:
    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str


def list_model_files(
    repo_id: str,
    revision: str = "main",
) -> list[ModelFile]:

    validate_repo_id(repo_id)

    api = HfApi()

    info = api.model_info(
        repo_id=repo_id,
        revision=revision,
        files_metadata=True,
        token=get_token() or False,
    )

    if not info.sha:
        raise RuntimeError(
            "Unable to resolve repository revision."
        )

    models = []

    for file in info.siblings or []:
        filename = file.rfilename

        # Only GGUF files
        if not filename.lower().endswith(".gguf"):
            continue

        # Ignore vision projectors for now
        if filename.lower().startswith("mmproj"):
            continue

        # Ignore nested and split models for now
        if "/" in filename or "\\" in filename:
            continue

        if re.search(
            r"-\d+-of-\d+\.gguf$",
            filename,
            re.IGNORECASE,
        ):
            continue

        # Require verifiable metadata
        if file.size is None or file.lfs is None:
            continue

        checksum = file.lfs.sha256

        if not checksum:
            continue

        models.append(
            ModelFile(
                repo_id=info.id,
                revision=info.sha,
                filename=filename,
                size=file.size,
                sha256=checksum,
            )
        )

    return models


def resolve_model(
    repo_id: str,
    filename: str,
    revision: str = "main",
) -> ModelFile:

    models = list_model_files(
        repo_id=repo_id,
        revision=revision,
    )

    for model in models:
        if model.filename == filename:
            return model

    raise RuntimeError(
        f"Supported model file not found: {filename}"
    )


def verify_model(
    path: Path,
    model: ModelFile,
) -> bool:

    if not path.is_file():
        return False

    # Cheap verification first
    if path.stat().st_size != model.size:
        print(f"File size mismatch: {path.name}")
        return False

    # Verify GGUF header
    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            print(f"Invalid GGUF header: {path.name}")
            return False

    # Full integrity verification
    print(f"Verifying SHA256: {path.name}")

    actual_sha256 = sha256_file(path)

    if actual_sha256.lower() != model.sha256.lower():
        print("Checksum mismatch.")
        print(f"Expected: {model.sha256}")
        print(f"Actual:   {actual_sha256}")

        return False

    return True

def ensure_model(
    model: ModelFile,
    models_dir: Path | None = None,
) -> Path:

    if models_dir is None:
        models_dir = load_settings().models_dir

    models_dir = models_dir.expanduser().resolve()

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Our managed storage directory
    destination = (
        models_dir
        / "huggingface"
        / model.repo_id
        / model.revision
    )

    managed_file = destination / model.filename

    # Ensure managed paths stay within model storage
    if not managed_file.resolve().is_relative_to(models_dir):
        raise RuntimeError("Invalid model destination.")

    # Level 1: Check managed model
    if managed_file.exists():
        print("Checking managed model...")

        if verify_model(managed_file, model):
            print("Managed model verified. Skipping download.")
            return managed_file

        print("Managed model invalid.")

    # Level 2: Check existing user model
    existing_file = models_dir / model.filename

    if existing_file.exists():
        print("Checking existing user model...")

        if verify_model(existing_file, model):
            print("Existing model verified. Reusing file.")
            return existing_file

        print("Existing file does not match requested model.")
        print("Preserving existing user file.")

    # Level 3: Download or repair managed model
    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Downloading {model.filename}...")
    print(f"Revision: {model.revision}")

    downloaded_path = Path(
        hf_hub_download(
            repo_id=model.repo_id,
            filename=model.filename,
            revision=model.revision,
            local_dir=destination,
            force_download=managed_file.exists(),
            token=get_token() or False,
        )
    )

    # Verify downloaded contents
    if not verify_model(downloaded_path, model):
        raise RuntimeError(
            f"Downloaded model failed verification: "
            f"{downloaded_path}"
        )

    print("Model downloaded and verified successfully.")

    return downloaded_path

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Hugging Face model manager"
    )

    parser.add_argument("repo_id")
    parser.add_argument("--filename")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--revision", default="main")

    args = parser.parse_args()

    # List available models
    if args.filename is None:
        models = list_model_files(
            repo_id=args.repo_id,
            revision=args.revision,
        )

        for model in models:
            size_gib = model.size / (1024 ** 3)

            print(
                f"{model.filename:<45} "
                f"{size_gib:.2f} GiB"
            )

        return

    # # Download a selected model
    # if args.models_dir is None:
    #     parser.error(
    #         "--models-dir is required for downloading."
    #     )

    model = resolve_model(
        repo_id=args.repo_id,
        filename=args.filename,
        revision=args.revision,
    )

    print(f"Model:    {model.filename}")
    print(f"Revision: {model.revision}")
    print(f"SHA256:   {model.sha256}")

    path = ensure_model(
        model=model,
        models_dir=args.models_dir,
    )

    print()
    print(f"Model ready: {path}")


if __name__ == "__main__":
    main()