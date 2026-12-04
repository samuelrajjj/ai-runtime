from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

RUNTIME_DIR = ROOT_DIR / ".runtime"
CACHE_DIR = ROOT_DIR / ".cache"

DOWNLOAD_DIR = CACHE_DIR / "downloads"
LLAMA_CPP_DIR = RUNTIME_DIR / "llama.cpp"