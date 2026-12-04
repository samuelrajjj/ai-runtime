#!/usr/bin/env bash

set -euo pipefail

# Project root
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Versions
UV_VERSION="0.13.8"
PYTHON_VERSION="3.12.16"

# Directories
RUNTIME_DIR="$ROOT_DIR/.runtime"
UV_DIR="$RUNTIME_DIR/uv"
PYTHON_DIR="$RUNTIME_DIR/python"
CACHE_DIR="$ROOT_DIR/.cache"

# Isolated environment
export UV_UNMANAGED_INSTALL="$UV_DIR"
export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"
export UV_CACHE_DIR="$CACHE_DIR/uv"
export UV_PROJECT_ENVIRONMENT="$ROOT_DIR/.venv"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_PYTHON_INSTALL_BIN=0
export UV_NO_MODIFY_PATH=1

# Create directories
mkdir -p "$UV_DIR" "$PYTHON_DIR" "$CACHE_DIR"

UV="$UV_DIR/uv"

# Install uv if missing or version differs
if [[ ! -x "$UV" ]] ||
   [[ "$("$UV" --version | awk '{print $2}')" != "$UV_VERSION" ]]; then

    echo "Installing uv $UV_VERSION..."

    curl -LsSf \
        "https://astral.sh/uv/$UV_VERSION/install.sh" |
        sh

else
    echo "uv $UV_VERSION already installed."
fi

# Install managed Python
echo "Ensuring Python $PYTHON_VERSION is installed..."

"$UV" python install "$PYTHON_VERSION"

# Verify installation
echo
echo "Installed versions:"

"$UV" --version

PYTHON="$("$UV" python find "$PYTHON_VERSION")"

"$PYTHON" --version

echo
echo "uv location:     $UV"
echo "Python location: $PYTHON"
echo
echo "Bootstrap completed successfully."

# "$UV" sync --locked