# Project directories
$RootDir = Split-Path -Parent $PSScriptRoot

$RuntimeDir = Join-Path $RootDir ".runtime"
$CacheDir = Join-Path $RootDir ".cache"

$UvDir = Join-Path $RuntimeDir "uv"
$PythonDir = Join-Path $RuntimeDir "python"

# Executables
$Uv = Join-Path $UvDir "uv.exe"

# uv environment configuration
$env:UV_UNMANAGED_INSTALL = $UvDir
$env:UV_PYTHON_INSTALL_DIR = $PythonDir
$env:UV_CACHE_DIR = Join-Path $CacheDir "uv"
$env:UV_PROJECT_ENVIRONMENT = Join-Path $RootDir ".venv"

$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_PYTHON_INSTALL_BIN = "0"
$env:UV_NO_MODIFY_PATH = "1"

# Windows-specific configuration
$env:UV_PYTHON_NO_REGISTRY = "1"

# Hugging Face environment configuration
$env:HF_HOME = Join-Path $RootDir ".config\huggingface"
$env:HF_TOKEN_PATH = Join-Path $env:HF_HOME "token"

$env:HF_HUB_CACHE = Join-Path $CacheDir "huggingface\hub"
$env:HF_XET_CACHE = Join-Path $CacheDir "huggingface\xet"
$env:HF_ASSETS_CACHE = Join-Path $CacheDir "huggingface\assets"

$env:HF_HUB_DISABLE_TELEMETRY = "1"