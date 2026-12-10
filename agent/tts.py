"""Text to speech with Kokoro-82M through ONNX Runtime, on the GPU when possible.

Two speed fixes over the plain kokoro-onnx package:
  * one espeak phonemizer is created at start and reused (the package makes a
    new one per call, which costs about 370 ms);
  * cuDNN may use as much workspace as it needs, otherwise many convolutions
    fall back to a slow path.
"""
import time

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro
from kokoro_onnx.tokenizer import Tokenizer
from phonemizer.backend import EspeakBackend

from . import stt  # noqa: F401  (adds the NVIDIA DLL folders on Windows)
from .config import KOKORO_MODEL, KOKORO_VOICE, KOKORO_VOICES, TTS_SAMPLE_RATE
from .events import log_event

CUDA_OPTIONS = {
    "cudnn_conv_algo_search": "EXHAUSTIVE",
    "cudnn_conv_use_max_workspace": "1",
    "cudnn_conv1d_pad_to_nc1d": "1",
    # Grow GPU memory only by what is needed (default doubles it), so the
    # three models stay inside the 6 GB card.
    "arena_extend_strategy": "kSameAsRequested",
}

_kokoro = None
_phonemizer = None


def load_tts():
    """Load Kokoro (GPU if available) and warm it up: the first calls are slow."""
    global _kokoro, _phonemizer
    options = ort.SessionOptions()
    options.log_severity_level = 3  # hide ONNX Runtime's warnings
    session = ort.InferenceSession(
        str(KOKORO_MODEL), options,
        providers=[("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"],
    )
    _kokoro = Kokoro.from_session(session, str(KOKORO_VOICES))
    _phonemizer = EspeakBackend("en-us", preserve_punctuation=True, with_stress=True)
    t = time.monotonic()
    for text in ("Hello there, I am ready.", "Sure.", "That looks like a red cup, I think."):
        synthesize(text)
    log_event("tts_ready", device=session.get_providers()[0],
              warmup_ms=round((time.monotonic() - t) * 1000))


def phonemes(text: str) -> str:
    raw = _phonemizer.phonemize([Tokenizer.normalize_text(text)])[0]
    return "".join(c for c in raw if c in _kokoro.tokenizer.vocab).strip()


def synthesize(text: str) -> np.ndarray:
    """Speech for `text` as float32 samples at TTS_SAMPLE_RATE."""
    samples, sample_rate = _kokoro.create(phonemes(text), voice=KOKORO_VOICE,
                                          speed=1.0, is_phonemes=True)
    assert sample_rate == TTS_SAMPLE_RATE, sample_rate
    return samples.astype(np.float32)
