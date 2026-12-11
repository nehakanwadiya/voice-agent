"""Text to speech with Kokoro-82M through ONNX Runtime, on the GPU when possible.

Speed fixes over the plain kokoro-onnx package:
  * one espeak phonemizer is created at start and reused (the package makes a
    new one per call, which costs about 370 ms);
  * the model's STFT step, which ONNX Runtime can only run on the CPU, is
    replaced by an equal GPU convolution (see kokoro_gpu.py);
  * cuDNN may use as much workspace as it needs, otherwise many convolutions
    fall back to a very slow path.
New 3-word phrase: about 450-600 ms before, about 390 ms after (RTX 3050 laptop).
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro
from kokoro_onnx.tokenizer import Tokenizer
from phonemizer.backend import EspeakBackend

from . import kokoro_gpu
from . import stt  # noqa: F401  (adds the NVIDIA DLL folders on Windows)
from .config import (KOKORO_MODEL, KOKORO_VOICE, KOKORO_VOICES, PIPER_DIR, TTS_SAMPLE_RATE,
                     TTS_VOICE)
from .events import log_event

CUDA_OPTIONS = {
    # EXHAUSTIVE: with DEFAULT, cuDNN picked a "fallback" convolution in some
    # processes (e.g. started from a normal terminal) that made each phrase
    # take 4-6 s instead of 0.4 s. EXHAUSTIVE was fast in every process tested.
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
    """Load the chosen voice (TTS_VOICE) and warm it up: the first calls are slow."""
    if TTS_VOICE != "kokoro":
        _piper.load(TTS_VOICE)
        return
    global _kokoro, _phonemizer
    gpu_model = Path(KOKORO_MODEL).with_name(Path(KOKORO_MODEL).stem + "-gpu.onnx")
    if not gpu_model.exists():
        kokoro_gpu.convert(Path(KOKORO_MODEL), gpu_model)   # once, about 2 s
    options = ort.SessionOptions()
    options.log_severity_level = 3  # hide ONNX Runtime's warnings
    session = ort.InferenceSession(
        str(gpu_model), options,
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
    if _piper.session is not None:
        return _piper.synthesize(text)
    samples, sample_rate = _kokoro.create(phonemes(text), voice=KOKORO_VOICE,
                                          speed=1.0, is_phonemes=True)
    assert sample_rate == TTS_SAMPLE_RATE, sample_rate
    return samples.astype(np.float32)


class _Piper:
    """A Piper voice (VITS model, about 63 MB) run straight with ONNX Runtime on the CPU.

    Piper's own package is not used: its espeak DLL is unsigned and Windows
    Smart App Control blocks it. Phonemes come from the same espeak-ng that
    Kokoro uses, mapped to the voice's phoneme ids as Piper does:
    ^ _ p1 _ p2 _ ... $ (start, a pad after every phoneme, end).
    """

    def __init__(self):
        self.session = None

    def load(self, name: str):
        import json
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        path = PIPER_DIR / f"{name}.onnx"
        if not path.exists():
            raise RuntimeError(f"Piper voice {path} not found (TTS_VOICE={name})")
        config = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
        self.ids = config["phoneme_id_map"]
        self.rate = config["audio"]["sample_rate"]
        inf = config["inference"]
        self.scales = np.array([inf["noise_scale"], inf["length_scale"], inf["noise_w"]], np.float32)
        self.espeak = EspeakBackend("en-us", preserve_punctuation=True, with_stress=True)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        # CPU: every phrase has a new length, which makes cuDNN slow, and the
        # graphics card stays free for the vision model.
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        t = time.monotonic()
        for text in ("Hello there, I am ready.", "Sure."):
            self.synthesize(text)
        log_event("tts_ready", voice=name, device="CPUExecutionProvider",
                  warmup_ms=round((time.monotonic() - t) * 1000))

    def synthesize(self, text: str) -> np.ndarray:
        phonemes = self.espeak.phonemize([text])[0].strip()
        ids = self.ids["^"] + self.ids["_"]
        for ch in phonemes:
            if ch in self.ids:
                ids += self.ids[ch] + self.ids["_"]
        ids += self.ids["$"]
        x = np.array([ids], np.int64)
        audio = self.session.run(None, {"input": x, "input_lengths": np.array([x.shape[1]], np.int64),
                                        "scales": self.scales})[0].squeeze().astype(np.float32)
        # Piper speaks at 22,050 Hz; the page plays 24 kHz.
        n = round(len(audio) * TTS_SAMPLE_RATE / self.rate)
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


_piper = _Piper()
