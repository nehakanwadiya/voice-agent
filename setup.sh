#!/usr/bin/env bash
# One-command setup on macOS and Linux:  bash setup.sh
# Needs Python 3.11 and Ollama (https://ollama.com/download).
# Works with an NVIDIA GPU (Linux), an Apple Silicon Mac, or only a CPU (slower).
set -e
cd "$(dirname "$0")"

PY=$(command -v python3.11 || command -v python3)
if [ ! -d .venv ]; then
    echo "Creating the Python virtual environment with $PY..."
    "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt
mkdir -p logs
.venv/bin/python download_models.py

# llama-server runs the vision model. Ollama only provides the model files here.
if ! command -v llama-server >/dev/null; then
    if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null; then
        echo "Installing llama.cpp (llama-server) with Homebrew..."
        brew install llama.cpp
    else
        echo "Install llama-server: https://github.com/ggml-org/llama.cpp/releases"
        echo "(or set LLAMA_SERVER=/path/to/llama-server). Docker is the easy alternative: see README."
    fi
fi

MODEL="qwen3-vl:2b-instruct-q4_K_M"
if command -v ollama >/dev/null; then
    ollama pull "$MODEL"
else
    echo "Install Ollama (https://ollama.com/download), then run: ollama pull $MODEL"
fi

echo
echo "Setup done. Start:  .venv/bin/python -m uvicorn server:app"
echo "Then open http://localhost:8000 and click Start talking."
