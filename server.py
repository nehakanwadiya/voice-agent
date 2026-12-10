import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
EVENT_LOG = LOG_DIR / "events.jsonl"

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512                # 32 ms per Silero window
FRAME_BYTES = FRAME_SAMPLES * 2    # 16-bit samples
SPEECH_THRESHOLD = 0.5             # probability above this = speech
SILENCE_THRESHOLD = 0.35           # probability below this = silence
END_SILENCE_MS = 200               # this much silence ends the turn
END_SILENCE_FRAMES = -(-END_SILENCE_MS // 32)  # rounded up: 7 windows

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load the Silero VAD model once, when the server starts.
_opts = ort.SessionOptions()
_opts.inter_op_num_threads = 1
_opts.intra_op_num_threads = 1
VAD_SESSION = ort.InferenceSession(
    str(BASE_DIR / "models" / "silero_vad.onnx"),
    sess_options=_opts,
    providers=["CPUExecutionProvider"],
)


class SileroVAD:
    """Gives the probability that a 32 ms window of audio contains speech.

    The model remembers what it heard before (its "state"), so each
    connection gets its own SileroVAD object.
    """

    def __init__(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)  # last 64 samples
        self.sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame[np.newaxis, :]], axis=1)
        out, self.state = VAD_SESSION.run(
            None, {"input": x, "state": self.state, "sr": self.sr}
        )
        self.context = x[:, -64:]
        return float(out[0][0])


def log_event(event: str, **fields):
    """Print an event and add it as one JSON line to logs/events.jsonl."""
    record = {"t": round(time.monotonic(), 4), "event": event, **fields}
    print(record)
    with EVENT_LOG.open("a") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    log_event("connected")

    vad = SileroVAD()
    buffer = bytearray()
    speaking = False
    speech_start_t = 0.0
    last_voice_t = 0.0
    silent_frames = 0

    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            log_event("disconnected")
            break

        if message.get("text") is not None:
            text = message["text"]
            print(f"received: {text}")
            await websocket.send_text(f"echo: {text}")
            continue

        # Binary message = microphone audio (16-bit PCM, 16 kHz, mono).
        buffer.extend(message["bytes"])
        while len(buffer) >= FRAME_BYTES:
            chunk = bytes(buffer[:FRAME_BYTES])
            del buffer[:FRAME_BYTES]
            frame = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            prob = vad(frame)
            now = time.monotonic()

            if not speaking:
                if prob >= SPEECH_THRESHOLD:
                    speaking = True
                    speech_start_t = now
                    last_voice_t = now
                    silent_frames = 0
                    log_event("speech_start", prob=round(prob, 3))
                    await websocket.send_text(json.dumps({"type": "speech_start"}))
            else:
                if prob >= SILENCE_THRESHOLD:
                    last_voice_t = now
                    silent_frames = 0
                else:
                    silent_frames += 1
                    if silent_frames >= END_SILENCE_FRAMES:
                        speaking = False
                        duration_ms = round((last_voice_t - speech_start_t) * 1000)
                        log_event(
                            "speech_end",
                            last_voice_t=round(last_voice_t, 4),
                            decided_after_ms=round((now - last_voice_t) * 1000),
                            duration_ms=duration_ms,
                        )
                        await websocket.send_text(
                            json.dumps({"type": "speech_end", "duration_ms": duration_ms})
                        )
