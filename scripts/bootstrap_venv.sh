#!/bin/bash
set -e

# Configuration
VENV_DIR=".venv"
PYTHON_EXE="python3"

echo "=== Bootstrapping Python Virtual Environment ==="

# Check if python3 exists
if ! command -v $PYTHON_EXE &> /dev/null; then
    echo "Error: $PYTHON_EXE not found. Please install Python 3."
    exit 1
fi

# Create venv if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR..."
    $PYTHON_EXE -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists."
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
if command -v uv &> /dev/null; then
    echo "Using 'uv' for fast dependency installation..."
    uv pip install -r requirements.txt
else
    echo "Using 'pip' for dependency installation..."
    pip install -r requirements.txt
fi

echo "=== Environment Ready ==="
python --version
pip list | grep -E "transformers|torch|numpy"
