# One-command setup on Windows:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Needs Python 3.11 (python.org installer) and an NVIDIA driver for the GPU.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating the Python 3.11 virtual environment..."
    py -3.11 -m venv .venv
}
$python = ".\.venv\Scripts\python.exe"

Write-Host "Installing packages..."
& $python -m pip install -r requirements.txt

New-Item -ItemType Directory -Force models, logs | Out-Null
if (-not (Test-Path "models\silero_vad.onnx")) {
    Write-Host "Downloading the Silero VAD model..."
    Invoke-WebRequest "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" -OutFile "models\silero_vad.onnx"
}

Write-Host ""
Write-Host "Setup done. The speech model (about 500 MB) downloads on the first start."
Write-Host "Start the server:   $python -m uvicorn server:app"
Write-Host "Then open http://localhost:8000 and click Start."
