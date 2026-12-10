"""All tunable numbers in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

# Audio
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512                 # one Silero window
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE   # 32 ms
FRAME_BYTES = FRAME_SAMPLES * 2     # 16-bit samples

# Voice activity detection
SPEECH_THRESHOLD = 0.5      # probability above this = speech
SILENCE_THRESHOLD = 0.35    # probability below this = silence
END_SILENCE_MS = 200        # this much silence ends the turn
MIN_SPEECH_MS = 250         # shorter turns are blips (clicks, breaths): ignored
PREROLL_FRAMES = 10         # keep 320 ms from just before speech_start

# Speech to text
WHISPER_MODEL = "small.en"
PARTIAL_EVERY_SAMPLES = SAMPLE_RATE   # live text after each 1 s of speech

# Visual buffering (Phase 2)
KEYFRAME_CHANGE = 6.0       # mean pixel difference (0-255, 32x32 grey) that makes a new keyframe
SETTLE_DIFF = 2.5           # once still again, refresh a keyframe that differs by more than this
STABLE_DIFF = 1.5           # two frames closer than this = the camera view is still
BLUR_RATIO = 0.5           # sharper than half the recent median, or the frame is "blurry"
BUFFER_SECONDS = 15         # keyframes older than this are forgotten
SELECT_MAX = 3              # frames sent to the vision model per turn
SELECT_MIN_DIFF = 12.0      # an extra frame must differ this much from the others (a moving head does not)
SELECT_WIDTH = 448          # their width in pixels
TOKEN_PATCH_PX = 32         # Qwen3-VL: about one token per 32x32 pixels (estimate)
TURN_LOOKBACK_S = 1.0       # also consider frames from just before the turn

# Transport: binary messages are [type: 1 byte][client time ms: float64][payload]
TYPE_AUDIO = 1
TYPE_VIDEO = 2
HEADER_BYTES = 9
IDLE_TIMEOUT_S = 10         # close a connection that sends nothing for this long
SUMMARY_EVERY_S = 5         # how often to log transport statistics
