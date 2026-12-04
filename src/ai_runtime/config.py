import json

from dataclasses import dataclass
from pathlib import Path

from ai_runtime.paths import CONFIG_FILE


@dataclass
class Settings:
    models_dir: Path


def default_settings() -> Settings:
    return Settings(
        models_dir=Path.home() / "AI" / "models",
    )


def load_settings() -> Settings:
    if not CONFIG_FILE.is_file():
        settings = default_settings()
        save_settings(settings)
        return settings

    data = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    defaults = default_settings()

    return Settings(
        models_dir=Path(
            data.get("models_dir", str(defaults.models_dir))
        ).expanduser().resolve(),
    )


def save_settings(settings: Settings) -> None:
    CONFIG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {
        "models_dir": str(
            settings.models_dir.expanduser().resolve()
        ),
    }

    temporary = CONFIG_FILE.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(data, indent=4) + "\n",
        encoding="utf-8",
    )

    temporary.replace(CONFIG_FILE)


def set_models_dir(directory: Path) -> Settings:
    directory = directory.expanduser().resolve()

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings = load_settings()
    settings.models_dir = directory

    save_settings(settings)

    return settings


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="AI Runtime configuration manager"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser("show")

    models_parser = commands.add_parser(
        "set-models-dir"
    )

    models_parser.add_argument(
        "directory",
        type=Path,
    )

    commands.add_parser("reset")

    args = parser.parse_args()

    match args.command:
        case "show":
            settings = load_settings()

            print(f"Config file: {CONFIG_FILE}")
            print(f"Models directory: {settings.models_dir}")

        case "set-models-dir":
            settings = set_models_dir(args.directory)

            print("Configuration updated.")
            print(f"Models directory: {settings.models_dir}")

        case "reset":
            settings = default_settings()
            save_settings(settings)

            print("Configuration reset.")
            print(f"Models directory: {settings.models_dir}")


if __name__ == "__main__":
    main()