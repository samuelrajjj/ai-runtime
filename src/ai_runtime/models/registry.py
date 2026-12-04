import json
import stat
import tempfile

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from ai_runtime.paths import MODEL_REGISTRY_FILE
from ai_runtime.downloader import sha256_file
from ai_runtime.models.types import ModelFile

from typing import Any

from ai_runtime.models.gguf import (
    inspect_gguf,
    summarize_model,
)

@dataclass(frozen=True)
class RegistryEntry:
    model: ModelFile
    path: str
    fingerprint: dict[str, int] | None
    verified_at: str

    gguf_summary: dict[str, Any] | None = None

def load_registry() -> dict[str, RegistryEntry]:
    if not MODEL_REGISTRY_FILE.exists():
        return {}

    content = MODEL_REGISTRY_FILE.read_text(
        encoding="utf-8"
    ).strip()

    # Handle an empty registry file
    if not content:
        return {}

    try:
        data = json.loads(content)

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid model registry: {MODEL_REGISTRY_FILE}"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError("Invalid registry format.")

    if data.get("version") != 1:
        raise RuntimeError(
            "Unsupported model registry version."
        )

    if not isinstance(data.get("models"), dict):
        raise RuntimeError("Invalid registry models field.")

    return {
        key: RegistryEntry(
            model=ModelFile(**entry["model"]),
            path=entry["path"],
            fingerprint=entry["fingerprint"],
            verified_at=entry["verified_at"],
            gguf_summary=entry.get("gguf_summary"),
        )
        for key, entry in data["models"].items()
    }


def save_registry(
    registry: dict[str, RegistryEntry],
) -> None:

    MODEL_REGISTRY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {
        "version": 1,
        "models": {
            key: asdict(entry)
            for key, entry in registry.items()
        },
    }

    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=MODEL_REGISTRY_FILE.parent,
            prefix=".models-",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)

            json.dump(data, file, indent=4)
            file.write("\n")

        temporary.replace(MODEL_REGISTRY_FILE)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def get_fingerprint(
    path: Path,
) -> dict[str, int] | None:

    try:
        info = path.stat()

    except (FileNotFoundError, NotADirectoryError):
        return None

    if not stat.S_ISREG(info.st_mode):
        return None

    return {
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "device": info.st_dev,
        "inode": info.st_ino,
    }

def verify_model(
    path: Path,
    model: ModelFile,
    *,
    full: bool = False,
) -> bool:

    path = path.expanduser().resolve()
    key = str(path)

    registry = load_registry()
    entry = registry.get(key)

    fingerprint = get_fingerprint(path)

    same_model = (
        entry is not None
        and entry.model == model
    )

    def invalidate() -> bool:
        if same_model and entry is not None:
            registry[key] = replace(
                entry,
                fingerprint=None,
                gguf_summary=None,
            )
            save_registry(registry)

        return False

    # Check file existence
    if fingerprint is None:
        return invalidate()

    # Check expected size
    if fingerprint["size"] != model.size:
        print(f"File size mismatch: {path.name}")
        return invalidate()

    # Fast verification using previous registry entry
    if (
        not full
        and same_model
        and entry is not None
        and entry.fingerprint == fingerprint
    ):
        print(f"Registry cache hit: {path.name}")
        return True

    # Check GGUF header
    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            print(f"Invalid GGUF header: {path.name}")
            return invalidate()

    # Full SHA256 verification
    print(f"Verifying SHA256: {path.name}")

    actual_sha256 = sha256_file(path)

    # Detect changes during verification
    if get_fingerprint(path) != fingerprint:
        raise RuntimeError(
            "Model file changed during verification."
        )

    if actual_sha256.lower() != model.sha256.lower():
        print("Checksum mismatch.")
        print(f"Expected: {model.sha256}")
        print(f"Actual:   {actual_sha256}")

        return invalidate()

    # Register successfully verified model
    registry[key] = RegistryEntry(
        model=model,
        path=key,
        fingerprint=fingerprint,
        verified_at=datetime.now(
            timezone.utc
        ).isoformat(),
    )

    save_registry(registry)

    print("Model verified and registered.")

    return True

def list_registered_models() -> list[RegistryEntry]:
    registry = load_registry()

    return sorted(
        registry.values(),
        key=lambda entry: (
            entry.model.repo_id,
            entry.model.filename,
            entry.path,
        ),
    )

def get_model_status(entry: RegistryEntry) -> str:
    fingerprint = get_fingerprint(
        Path(entry.path)
    )

    if fingerprint is None:
        return "missing"

    if entry.fingerprint is None:
        return "unverified"

    if fingerprint != entry.fingerprint:
        return "modified"

    return "unchanged"

def verify_registered_model(path: Path) -> bool:
    path = path.expanduser().resolve()

    registry = load_registry()
    entry = registry.get(str(path))

    if entry is None:
        raise RuntimeError(
            f"Model is not registered: {path}"
        )

    return verify_model(
        path=path,
        model=entry.model,
        full=True,
    )

def resolve_local_model(
    repo_id: str,
    filename: str,
    revision: str | None = None,
) -> Path:

    matches = []

    for entry in list_registered_models():

        if entry.model.repo_id != repo_id:
            continue

        if entry.model.filename != filename:
            continue

        if (
            revision is not None
            and entry.model.revision != revision
        ):
            continue

        path = Path(entry.path)

        if verify_model(path, entry.model):
            matches.append(path)

    if not matches:
        raise RuntimeError(
            f"No valid local model found: {filename}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            "Multiple local models match. "
            "Specify a revision or select a registered path."
        )

    return matches[0]

def get_registered_summary(
    path: Path,
    *,
    refresh: bool = False,
) -> dict[str, Any]:

    path = path.expanduser().resolve()
    key = str(path)

    registry = load_registry()
    entry = registry.get(key)

    if entry is None:
        raise RuntimeError(
            f"Model is not registered: {path}"
        )

    # Verify model integrity using our existing registry
    if not verify_model(path, entry.model):
        raise RuntimeError(
            f"Model verification failed: {path}"
        )

    # Reload because verification may update the registry
    registry = load_registry()
    entry = registry[key]

    fingerprint = get_fingerprint(path)

    if (
        fingerprint is None
        or fingerprint != entry.fingerprint
    ):
        raise RuntimeError(
            "Model changed after verification."
        )

    # Reuse previously inspected metadata
    if (
        not refresh
        and entry.gguf_summary is not None
    ):
        return entry.gguf_summary

    # Parse model metadata
    gguf = inspect_gguf(path)
    summary = summarize_model(gguf)

    # Convert dataclass metadata values into JSON-safe data
    summary = json.loads(
        json.dumps(summary, default=asdict)
    )

    # Ensure the model didn't change during inspection
    if get_fingerprint(path) != fingerprint:
        raise RuntimeError(
            "Model changed during inspection."
        )

    # Save updated model metadata
    registry[key] = replace(
        entry,
        gguf_summary=summary,
    )

    save_registry(registry)

    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Local model registry"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    inspect_parser = commands.add_parser("inspect")

    inspect_parser.add_argument(
        "path",
        type=Path,
    )

    inspect_parser.add_argument(
        "--refresh",
        action="store_true",
    )

    commands.add_parser("list")

    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("path", type=Path)

    resolve_parser = commands.add_parser("resolve")
    resolve_parser.add_argument("repo_id")
    resolve_parser.add_argument("filename")
    resolve_parser.add_argument("--revision")

    args = parser.parse_args()

    match args.command:
        case "list":
            entries = list_registered_models()

            if not entries:
                print("No registered models.")
                return

            for entry in entries:
                model = entry.model
                size_gib = model.size / (1024 ** 3)

                print()
                print(f"Model:    {model.filename}")
                print(f"Repo:     {model.repo_id}")
                print(f"Revision: {model.revision}")
                print(f"Size:     {size_gib:.2f} GiB")
                print(f"Status:   {get_model_status(entry)}")
                print(f"Path:     {entry.path}")

        case "verify":
            if verify_registered_model(args.path):
                print("Model integrity verified.")
            else:
                raise SystemExit(
                    "Model verification failed."
                )

        case "resolve":
            path = resolve_local_model(
                repo_id=args.repo_id,
                filename=args.filename,
                revision=args.revision,
            )

            print(f"Model ready: {path}")

        case "inspect":
            summary = get_registered_summary(
                path=args.path,
                refresh=args.refresh,
            )

            print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()