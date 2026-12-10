import asyncio
import glob
import json
import os
import site
import time
from collections import deque
from pathlib import Path

# faster-whisper needs NVIDIA's CUDA libraries (cuBLAS, cuDNN). We installed
# them with pip, so tell Windows where their DLL files are before loading it.
for _sp in site.getsitepackages():
    for _bin in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
        os.add_dll_directory(_bin)
        os.environ["PATH"] = _bin + os.pathsep + os.environ["PATH"]

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"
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
PREROLL_FRAMES = 10                # keep 320 ms from just before speech_start
PARTIAL_EVERY_SAMPLES = SAMPLE_RATE  # transcribe again after each 1 s of new speech

# First byte of every binary message says what it carries.
TYPE_AUDIO = 1
TYPE_VIDEO = 2
LATEST_FRAME = LOG_DIR / "latest.jpg"  # newest camera frame, for checking by eye
FRAME_SUMMARY_SECONDS = 5              # print a frame summary this often

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def log_event(event: str, **fields):
    """Print an event and add it as one JSON line to logs/events.jsonl."""
    record = {"t": round(time.monotonic(), 4), "event": event, **fields}
    print(record)
    with EVENT_LOG.open("a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------- VAD ----

# Load the Silero VAD model once, when the server starts.
_opts = ort.SessionOptions()
_opts.inter_op_num_threads = 1
_opts.intra_op_num_threads = 1
VAD_SESSION = ort.InferenceSession(
    str(MODELS_DIR / "silero_vad.onnx"),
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


# -------------------------------------------------------- speech to text ----

def load_whisper() -> WhisperModel:
    """Load faster-whisper small.en on the GPU, or on the CPU if that fails."""
    root = str(MODELS_DIR / "whisper")
    try:
        model = WhisperModel("small.en", device="cuda",
                             compute_type="int8_float16", download_root=root)
        device = "cuda"
    except Exception as err:  # no GPU or CUDA libraries missing
        print(f"GPU load failed ({err}); using the CPU instead")
        model = WhisperModel("small.en", device="cpu",
                             compute_type="int8", download_root=root)
        device = "cpu"
    # The first transcription is slow (the GPU warms up), so do it now.
    t = time.monotonic()
    list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")[0])
    log_event("whisper_ready", device=device, warmup_ms=round((time.monotonic() - t) * 1000))
    return model


WHISPER = load_whisper()
WHISPER_LOCK = asyncio.Lock()  # one transcription at a time on the GPU


def transcribe(audio: np.ndarray) -> str:
    segments, _ = WHISPER.transcribe(
        audio,
        language="en",
        beam_size=1,                       # fastest decoding
        without_timestamps=True,
        condition_on_previous_text=False,
    )
    return "".join(s.text for s in segments).strip()


async def run_transcription(websocket, audio, turn, final, last_voice_t=0.0):
    """Transcribe in a background thread, then log it and send it to the page."""
    async with WHISPER_LOCK:
        started = time.monotonic()
        text = await asyncio.to_thread(transcribe, audio)
        done = time.monotonic()

    fields = {
        "turn": turn,
        "text": text,
        "audio_s": round(len(audio) / SAMPLE_RATE, 2),
        "transcribe_ms": round((done - started) * 1000),
    }
    if final:
        # How long after you actually stopped talking the final text was ready.
        fields["ready_after_last_voice_ms"] = round((done - last_voice_t) * 1000)
    log_event("transcript" if final else "partial", **fields)

    try:
        await websocket.send_text(json.dumps(
            {"type": "transcript", "final": final, "turn": turn, "text": text}
        ))
    except Exception:
        pass  # the page was closed meanwhile


# ------------------------------------------------------------ routes ----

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
    video_count = 0          # camera frames since the last summary
    video_bytes = 0
    summary_start = time.monotonic()

    preroll = deque(maxlen=PREROLL_FRAMES)  # audio from just before speech starts
    turn_audio = []                         # all frames of the current turn
    turn = 0
    new_samples = 0                         # speech since the last partial
    tasks = set()                           # running transcriptions

    def start_transcription(audio, final, voice_t=0.0):
        task = asyncio.create_task(
            run_transcription(websocket, audio, turn, final, voice_t)
        )
        tasks.add(task)
        task.add_done_callback(tasks.discard)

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

        data = message["bytes"]
        kind, payload = data[0], data[1:]

        if kind == TYPE_VIDEO:
            # A JPEG camera frame. Keep the newest one on disk and count them.
            LATEST_FRAME.write_bytes(payload)
            video_count += 1
            video_bytes += len(payload)
            now = time.monotonic()
            if now - summary_start >= FRAME_SUMMARY_SECONDS:
                log_event(
                    "video_summary",
                    frames=video_count,
                    fps=round(video_count / (now - summary_start), 1),
                    avg_kb=round(video_bytes / video_count / 1024, 1),
                )
                video_count = 0
                video_bytes = 0
                summary_start = now
            continue

        if kind != TYPE_AUDIO:
            continue

        # Audio: 16-bit PCM, 16 kHz, mono.
        buffer.extend(payload)
        while len(buffer) >= FRAME_BYTES:
            chunk = bytes(buffer[:FRAME_BYTES])
            del buffer[:FRAME_BYTES]
            frame = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            prob = vad(frame)
            now = time.monotonic()

            if not speaking:
                preroll.append(frame)
                if prob >= SPEECH_THRESHOLD:
                    speaking = True
                    turn += 1
                    speech_start_t = now
                    last_voice_t = now
                    silent_frames = 0
                    turn_audio = list(preroll)
                    new_samples = 0
                    log_event("speech_start", turn=turn, prob=round(prob, 3))
                    await websocket.send_text(json.dumps({"type": "speech_start", "turn": turn}))
                continue

            # We are inside a turn: keep every frame of it.
            turn_audio.append(frame)
            new_samples += FRAME_SAMPLES

            if prob >= SILENCE_THRESHOLD:
                last_voice_t = now
                silent_frames = 0
            else:
                silent_frames += 1

            if silent_frames >= END_SILENCE_FRAMES:
                speaking = False
                preroll.clear()
                duration_ms = round((last_voice_t - speech_start_t) * 1000)
                log_event(
                    "speech_end",
                    turn=turn,
                    last_voice_t=round(last_voice_t, 4),
                    decided_after_ms=round((now - last_voice_t) * 1000),
                    duration_ms=duration_ms,
                )
                await websocket.send_text(
                    json.dumps({"type": "speech_end", "turn": turn, "duration_ms": duration_ms})
                )
                # Final transcript of the whole turn.
                start_transcription(np.concatenate(turn_audio), True, last_voice_t)
            elif new_samples >= PARTIAL_EVERY_SAMPLES and not WHISPER_LOCK.locked():
                # About 1 s more speech and the GPU is free: update the live text.
                new_samples = 0
                start_transcription(np.concatenate(turn_audio), False)
