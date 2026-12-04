from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

RUNTIME_DIR = ROOT_DIR / ".runtime"
CACHE_DIR = ROOT_DIR / ".cache"
CONFIG_DIR = ROOT_DIR / ".config"

DOWNLOAD_DIR = CACHE_DIR / "downloads"
LLAMA_CPP_DIR = RUNTIME_DIR / "llama.cpp"

CONFIG_FILE = CONFIG_DIR / "settings.json"

MODEL_REGISTRY_FILE = CONFIG_DIR / "models.json"