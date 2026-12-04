#!/usr/bin/env bash

# Project directories
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUNTIME_DIR="$ROOT_DIR/.runtime"
CACHE_DIR="$ROOT_DIR/.cache"

UV_DIR="$RUNTIME_DIR/uv"
PYTHON_DIR="$RUNTIME_DIR/python"

# Executables
UV="$UV_DIR/uv"

# uv environment configuration
export UV_UNMANAGED_INSTALL="$UV_DIR"
export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"
export UV_CACHE_DIR="$CACHE_DIR/uv"
export UV_PROJECT_ENVIRONMENT="$ROOT_DIR/.venv"

export UV_PYTHON_PREFERENCE="only-managed"
export UV_PYTHON_INSTALL_BIN=0
export UV_NO_MODIFY_PATH=1

# Hugging Face environment configuration
export HF_HOME="$ROOT_DIR/.config/huggingface"
export HF_TOKEN_PATH="$HF_HOME/token"

export HF_HUB_CACHE="$CACHE_DIR/huggingface/hub"
export HF_XET_CACHE="$CACHE_DIR/huggingface/xet"
export HF_ASSETS_CACHE="$CACHE_DIR/huggingface/assets"

export HF_HUB_DISABLE_TELEMETRY=1