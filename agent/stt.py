"""Speech to text with faster-whisper on the GPU, run as a background worker."""
import asyncio
import glob
import os
import site
import time

# faster-whisper needs NVIDIA's CUDA libraries (cuBLAS, cuDNN), installed with
# pip. Tell Windows where their DLL files are before faster-whisper loads.
if hasattr(os, "add_dll_directory"):
    for _sp in site.getsitepackages():
        for _bin in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
            os.add_dll_directory(_bin)
            os.environ["PATH"] = _bin + os.pathsep + os.environ["PATH"]

import numpy as np
from faster_whisper import WhisperModel

from .config import MODELS_DIR, SAMPLE_RATE, WHISPER_MODEL
from .events import log_event

_model = None
GPU_LOCK = asyncio.Lock()  # one transcription at a time on the GPU


def load_whisper():
    """Load the model on the GPU (or the CPU if that fails) and warm it up."""
    global _model
    root = str(MODELS_DIR / "whisper")
    try:
        _model = WhisperModel(WHISPER_MODEL, device="cuda",
                              compute_type="int8_float16", download_root=root)
        device = "cuda"
    except Exception as err:
        print(f"GPU load failed ({err}); using the CPU instead")
        _model = WhisperModel(WHISPER_MODEL, device="cpu",
                              compute_type="int8", download_root=root)
        device = "cpu"
    t = time.monotonic()
    transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # first call is slow
    log_event("whisper_ready", device=device,
              warmup_ms=round((time.monotonic() - t) * 1000))


def transcribe(audio: np.ndarray) -> str:
    segments, _ = _model.transcribe(
        audio,
        language="en",
        beam_size=1,                       # fastest decoding
        without_timestamps=True,
        condition_on_previous_text=False,
        hotwords="Nova",                   # the assistant's name (was heard as "Noah")
    )
    return "".join(s.text for s in segments).strip()


class Transcriber:
    """Takes transcription jobs from a queue and runs them one at a time.

    Results go to `out_queue` as messages for the browser. Live (partial)
    jobs are skipped while the worker is busy, so they never pile up; final
    jobs are always done.
    """

    def __init__(self, out_queue: asyncio.Queue):
        self.jobs = asyncio.Queue()
        self.out = out_queue
        self.busy = False

    def request_partial(self, turn: int, audio: np.ndarray) -> bool:
        if self.busy or not self.jobs.empty():
            return False
        self.jobs.put_nowait(("partial", turn, audio, 0.0, None))
        return True

    def request_final(self, turn: int, audio: np.ndarray, last_voice_t: float) -> asyncio.Future:
        """Queue the final transcription; the returned future gets the text."""
        future = asyncio.get_running_loop().create_future()
        self.jobs.put_nowait(("final", turn, audio, last_voice_t, future))
        return future

    async def run(self):
        while True:
            kind, turn, audio, last_voice_t, future = await self.jobs.get()
            self.busy = True
            try:
                async with GPU_LOCK:
                    started = time.monotonic()
                    text = await asyncio.to_thread(transcribe, audio)
                    done = time.monotonic()
            finally:
                self.busy = False

            final = kind == "final"
            fields = {
                "turn": turn,
                "text": text,
                "audio_s": round(len(audio) / SAMPLE_RATE, 2),
                "transcribe_ms": round((done - started) * 1000),
            }
            if final:
                # How long after you really stopped talking the text was ready.
                fields["ready_after_last_voice_ms"] = round((done - last_voice_t) * 1000)
            log_event("transcript" if final else "partial", **fields)
            if future is not None and not future.done():
                future.set_result(text)
            await self.out.put({"type": "transcript", "final": final,
                                "turn": turn, "text": text})
