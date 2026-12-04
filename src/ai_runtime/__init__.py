from ai_runtime.runtimes.llama_cpp import get_release_asset


def main() -> None:
    asset = get_release_asset()

    print("AI Runtime")
    print()
    print(f"llama.cpp version: {asset.version}")
    print(f"Release asset:     {asset.filename}")
    print(f"Download URL:      {asset.url}")