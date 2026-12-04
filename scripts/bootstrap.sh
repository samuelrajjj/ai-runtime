#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cd "$ROOT_DIR"

# Versions
UV_VERSION="0.13.8"
PYTHON_VERSION="$(tr -d '[:space:]' < .python-version)"

# Create directories
mkdir -p "$UV_DIR" "$PYTHON_DIR" "$CACHE_DIR"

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

# Locate the managed Python interpreter
PYTHON="$("$UV" python find --system "$PYTHON_VERSION")"

# Synchronize project dependencies
echo "Synchronizing project dependencies..."

"$UV" sync --locked --python "$PYTHON"

# Verify installation
echo
echo "Installed versions:"

"$UV" --version
"$PYTHON" --version
"$UV_PROJECT_ENVIRONMENT/bin/python" --version

echo
echo "uv location:     $UV"
echo "Python location: $PYTHON"
echo "Environment:     $UV_PROJECT_ENVIRONMENT"
echo
echo "Bootstrap completed successfully."