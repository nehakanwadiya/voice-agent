"""Download the small models Echo needs: Silero VAD and the Piper voice.

Used by setup.sh and the Docker image (setup.ps1 does the same in PowerShell).
Whisper downloads itself on the first start; the vision model comes from
Ollama (setup scripts) or from Hugging Face (Docker).
"""
import urllib.request
from pathlib import Path

MODELS = Path(__file__).parent / "models"
VOICE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
FILES = {
    "silero_vad.onnx": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    "piper/en_US-lessac-medium.onnx": VOICE,
    "piper/en_US-lessac-medium.onnx.json": VOICE + ".json",
}

for name, url in FILES.items():
    path = MODELS / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, path)
print("models ready")
