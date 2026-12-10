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

# Transport: binary messages are [type: 1 byte][client time ms: float64][payload]
TYPE_AUDIO = 1
TYPE_VIDEO = 2
HEADER_BYTES = 9
IDLE_TIMEOUT_S = 10         # close a connection that sends nothing for this long
SUMMARY_EVERY_S = 5         # how often to log transport statistics
