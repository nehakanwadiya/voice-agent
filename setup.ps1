# One-command setup on Windows:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Needs: Python 3.11 (python.org), an NVIDIA driver, and Ollama (https://ollama.com/download).
# Everything is free and runs on this computer; about 3.5 GB is downloaded once.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Get-File($url, $path) {
    if (-not (Test-Path $path)) {
        Write-Host "  downloading $path"
        Invoke-WebRequest $url -OutFile $path
    }
}

# 1. Python packages
if (-not (Test-Path ".venv")) {
    Write-Host "Creating the Python 3.11 virtual environment..."
    py -3.11 -m venv .venv
}
$python = ".\.venv\Scripts\python.exe"
Write-Host "Installing packages..."
& $python -m pip install --upgrade pip | Out-Null
& $python -m pip install -r requirements.txt

# 2. Small models: voice activity detection and the Piper voice
New-Item -ItemType Directory -Force models, models\piper, logs | Out-Null
Write-Host "Downloading models..."
Get-File "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" "models\silero_vad.onnx"
$voice = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
Get-File $voice "models\piper\en_US-lessac-medium.onnx"
Get-File "$voice.json" "models\piper\en_US-lessac-medium.onnx.json"

# 3. The vision-language model, through Ollama (only its files are used;
#    the agent runs Ollama's own llama-server itself)
$model = "qwen3-vl:2b-instruct-q4_K_M"
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Pulling $model with Ollama (about 1.9 GB)..."
    ollama pull $model
} else {
    Write-Host "Ollama is not installed. Install it from https://ollama.com/download, then run: ollama pull $model" -ForegroundColor Yellow
}

# 4. Speech-to-text (whisper base.en, about 150 MB) downloads on the first start.
Write-Host ""
Write-Host "Setup done."
Write-Host "Start the server:   $python -m uvicorn server:app"
Write-Host "Then open http://localhost:8000 and click Start talking."
Write-Host "Benchmarks:         see README.md, section 'Reproduce the numbers'."
