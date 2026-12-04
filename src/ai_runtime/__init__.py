from ai_runtime.runtimes.llama_cpp import (
    ensure_llama_cpp,
)


def main() -> None:
    print("AI Runtime")
    print("-" * 40)

    executable = ensure_llama_cpp()

    print()
    print(f"llama.cpp: {executable}")
    print("Runtime ready.")