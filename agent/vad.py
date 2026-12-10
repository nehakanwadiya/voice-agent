"""Voice activity detection: Silero VAD plus the rules that turn it into turns."""
import math

import numpy as np
import onnxruntime as ort

from .config import (END_SILENCE_MS, FRAME_MS, MIN_SPEECH_MS, MODELS_DIR,
                     SAMPLE_RATE, SILENCE_THRESHOLD, SPEECH_THRESHOLD)

_session = None


def _get_session():
    """Load the Silero ONNX model once and share it."""
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        _session = ort.InferenceSession(
            str(MODELS_DIR / "silero_vad.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    return _session


class SileroVAD:
    """Gives the probability that a 32 ms window (512 samples) contains speech.

    The model remembers what it heard before (its "state"), so each audio
    stream needs its own SileroVAD object.
    """

    def __init__(self):
        self.session = _get_session()
        self.sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)  # last 64 samples

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame[np.newaxis, :]], axis=1)
        out, self.state = self.session.run(
            None, {"input": x, "state": self.state, "sr": self.sr}
        )
        self.context = x[:, -64:]
        return float(out[0][0])


class TurnDetector:
    """Turns one speech probability per 32 ms window into turn events.

    It counts in audio windows, not wall-clock time, so it gives exactly the
    same answer live and in the offline benchmark.

    update() returns None or one event:
      {"type": "speech_start", "frame": i}
      {"type": "speech_end" | "speech_discarded", "start_frame", "last_voice_frame", "frame"}
    "speech_discarded" means the turn had less than MIN_SPEECH_MS of speech.
    """

    def __init__(self, speech_threshold=SPEECH_THRESHOLD,
                 silence_threshold=SILENCE_THRESHOLD,
                 end_silence_ms=END_SILENCE_MS, min_speech_ms=MIN_SPEECH_MS):
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        self.end_frames = math.ceil(end_silence_ms / FRAME_MS)
        self.min_frames = math.ceil(min_speech_ms / FRAME_MS)
        self.frame = -1
        self.speaking = False
        self.start_frame = 0
        self.last_voice_frame = 0
        self.silent = 0

    def update(self, prob: float):
        self.frame += 1
        if not self.speaking:
            if prob >= self.speech_threshold:
                self.speaking = True
                self.start_frame = self.last_voice_frame = self.frame
                self.silent = 0
                return {"type": "speech_start", "frame": self.frame}
            return None

        if prob >= self.silence_threshold:
            self.last_voice_frame = self.frame
            self.silent = 0
            return None

        self.silent += 1
        if self.silent < self.end_frames:
            return None

        self.speaking = False
        voiced = self.last_voice_frame - self.start_frame + 1
        kind = "speech_end" if voiced >= self.min_frames else "speech_discarded"
        return {"type": kind, "start_frame": self.start_frame,
                "last_voice_frame": self.last_voice_frame, "frame": self.frame}
