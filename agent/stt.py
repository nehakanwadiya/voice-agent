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
from .hardware import accelerator

_model = None


def load_whisper():
    """Load the model on an NVIDIA GPU if there is one, else the CPU, and warm it up."""
    global _model
    root = str(MODELS_DIR / "whisper")
    try:
        if accelerator() != "cuda":
            raise RuntimeError("no NVIDIA GPU")
        _model = WhisperModel(WHISPER_MODEL, device="cuda",
                              compute_type="float16", download_root=root)   # 20 ms faster than int8_float16
        device = "cuda"
    except Exception as err:
        print(f"Speech to text on the CPU ({err})")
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
        hotwords="Echo",                   # the assistant's name, so it is not misheard
    )
    return "".join(s.text for s in segments).strip()


class Transcriber:
    """Runs transcription jobs in two lanes, so live text never delays the final.

    Live (partial) jobs: at most one at a time, skipped while one is running.
    Final and early jobs: a queue of their own. The GPU still does one at a
    time, so when the user goes quiet while a live job is running, and that
    job already holds all the speech, its text is used as the final one
    (covering_partial) instead of transcribing the same audio again.
    Results go to `out_queue` as messages for the browser.
    """

    def __init__(self, out_queue: asyncio.Queue):
        self.jobs = asyncio.Queue()      # final and early jobs
        self.partial_job = None          # the one waiting live job, if any
        self.partial_ready = asyncio.Event()
        self.out = out_queue
        self.busy = False                # a live job is running
        self.running = None              # (turn, samples, future) of the running live job

    def request_partial(self, turn: int, audio: np.ndarray) -> bool:
        if self.busy or self.partial_job is not None:
            return False
        self.partial_job = (turn, audio)
        self.partial_ready.set()
        return True

    def request_final(self, turn: int, audio: np.ndarray, last_voice_t: float,
                      early: bool = False) -> asyncio.Future:
        """Queue the final transcription; the returned future gets the text.

        An early job is started as soon as the user goes quiet, before the
        turn is sure to be over. Its result is only published (publish_final)
        if the turn really ended there.
        """
        future = asyncio.get_running_loop().create_future()
        self.jobs.put_nowait(("early" if early else "final", turn, audio, last_voice_t, future))
        return future

    def covering_partial(self, turn: int, samples: int):
        """The running live job's future, if it already has `samples` of this turn."""
        if self.running and self.running[0] == turn and self.running[1] >= samples:
            return self.running[2]
        return None

    async def publish_final(self, turn: int, text: str, samples: int, last_voice_t: float):
        log_event("transcript", turn=turn, text=text, audio_s=round(samples / SAMPLE_RATE, 2),
                  early=True, ready_after_last_voice_ms=round((time.monotonic() - last_voice_t) * 1000))
        await self.out.put({"type": "transcript", "final": True, "turn": turn, "text": text})

    async def run(self):
        await asyncio.gather(self._final_lane(), self._partial_lane())

    async def _partial_lane(self):
        while True:
            await self.partial_ready.wait()
            self.partial_ready.clear()
            (turn, audio), self.partial_job = self.partial_job, None
            self.busy = True
            future = asyncio.get_running_loop().create_future()
            self.running = (turn, len(audio), future)
            try:
                started = time.monotonic()
                text = await asyncio.to_thread(transcribe, audio)
                done = time.monotonic()
            finally:
                self.busy = False
                self.running = None
            if not future.done():
                future.set_result(text)
            log_event("partial", turn=turn, text=text, audio_s=round(len(audio) / SAMPLE_RATE, 2),
                      transcribe_ms=round((done - started) * 1000))
            await self.out.put({"type": "transcript", "final": False, "turn": turn, "text": text})

    async def _final_lane(self):
        while True:
            kind, turn, audio, last_voice_t, future = await self.jobs.get()
            if future.cancelled():
                continue                 # an early job the user talked over
            started = time.monotonic()
            text = await asyncio.to_thread(transcribe, audio)
            done = time.monotonic()
            fields = {"turn": turn, "audio_s": round(len(audio) / SAMPLE_RATE, 2),
                      "transcribe_ms": round((done - started) * 1000)}
            if kind == "early":
                log_event("early_transcript", **fields)
            else:
                # How long after you really stopped talking the text was ready.
                log_event("transcript", text=text, **fields,
                          ready_after_last_voice_ms=round((done - last_voice_t) * 1000))
                await self.out.put({"type": "transcript", "final": True, "turn": turn, "text": text})
            if not future.done():
                future.set_result(text)
