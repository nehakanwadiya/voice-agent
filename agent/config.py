"""All tunable numbers in one place."""
import os
from pathlib import Path

from .hardware import accelerator

ON_CPU = accelerator() == "cpu"   # no NVIDIA or Apple GPU: lighter settings below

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
# Voiced 32 ms windows before talking over Echo stops her (1 = fastest, 2 ignores single clicks)
BARGE_IN_FRAMES = int(os.environ.get("BARGE_IN_FRAMES", 2))
MIN_SPEECH_MS = 250        # shorter turns are blips (clicks, breaths): ignored
PREROLL_FRAMES = 10         # keep 320 ms from just before speech_start

# Speech to text
# base.en: 0.10 s per question vs 0.22 s for small.en, same text on clean speech,
# 4 of 32 differ with loud noise (5 dB). WHISPER_MODEL=small.en for the careful one.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny.en" if ON_CPU else "base.en")   # tiny.en: ~4x faster on a CPU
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

# Vision-language model (Phase 3): Qwen3-VL, downloaded with Ollama, run by the
# llama-server program that comes inside Ollama (signed, so Windows allows it).

VLM_MODEL = os.environ.get("VLM_MODEL", "qwen3-vl:2b-instruct-q4_K_M")
OLLAMA_DIR = Path(os.environ.get(
    "OLLAMA_DIR", Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama"))


def _ollama_models_dir() -> Path:
    """Where `ollama pull` saved models. A terminal opened before OLLAMA_MODELS
    was set does not see it, so also read the saved user setting directly."""
    value = os.environ.get("OLLAMA_MODELS")
    if not value and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, "OLLAMA_MODELS")[0]
        except OSError:
            pass
    return Path(value) if value else Path.home() / ".ollama" / "models"


OLLAMA_MODELS = _ollama_models_dir()
# 0 = any free port, so each running agent owns its own model server
# (two agents sharing port 8090 once left one answering through the other's).
VLM_PORT = int(os.environ.get("VLM_PORT", 0))
VLM_RESTART_TRIES = 3       # restarts if the model server stops by itself
VLM_IMAGE_MIN_TOKENS = 64   # Ollama forces 1024 (it enlarges every picture); we keep pictures small
VLM_IMAGE_MAX_TOKENS = 128 if ON_CPU else 256   # a CPU reads pictures slowly
VLM_CONTEXT = 4096          # system + 8 past turns (some long, like recipes) + 3 pictures
VLM_MAX_TOKENS = 260        # about 170 words: room for a whole recipe; short answers stop by themselves
# Qwen's recommended sampling for the instruct model. With a low temperature
# and no presence penalty the 2B model kept repeating its previous answer.
VLM_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
HISTORY_TURNS = 8           # earlier exchanges (text only) sent with each question
MAX_SENTENCES = 10          # safety cap; the prompt asks for short answers unless more is wanted
# Pictures go to the model only when the question is about what the camera
# sees; otherwise the small model describes the picture whatever was said.
VISUAL_WORDS = [
    "see", "seeing", "look", "looking", "looks", "holding", "hold", "show", "showing",
    "camera", "picture", "image", "photo", "this", "these", "those", "what is it", "what's it",
    "color", "colour", "wearing", "wear", "shirt", "read", "written", "write",
    "number", "how many", "count", "shape", "behind", "front", "background",
    "describe", "which", "where", "room", "object", "thing", "hand", "hands",
    "face", "hair", "glasses", "doing", "arrow", "pointing", "left", "circle", "square",
    # body parts: "what is on my head?" is about the picture
    "head", "ear", "ears", "eye", "eyes", "nose", "mouth", "neck", "arm", "arms",
    "finger", "fingers", "nail", "nails", "wrist", "shoulder", "lap", "desk", "table", "wall",
]
# Kept short on purpose: the 2B model copies long instructions word for word
# (a longer persona made it repeat "I'm Echo, your voice assistant..." every turn).
SYSTEM_PROMPT = (   # used when camera pictures are attached
    "Your name is Echo; you are a voice assistant. The pictures show what the user's camera sees right now. "
    "Describe only what is visible; never guess anyone's ethnicity, race, religion, gender, age or other personal traits. "
    "Answer the user's last message in one or two short spoken sentences, plain words only."
)
SYSTEM_PROMPT_CHAT = (   # plain conversation, no pictures: don't mention images at all
    "Your name is Echo (a real name you are happy to give); you are a friendly AI voice assistant helping the user. You have no body, "
    "so you never eat, feel hungry or do things in the real world; the user is the one who does. "
    "You have no internet, so you cannot look up news, weather, scores or anything recent: "
    "say so instead of guessing, and never invent facts, dates or events. "
    "Use the earlier conversation only when the user's last message continues it, "
    "and never repeat an earlier answer. "
    "Answer the user's last message in one or two short spoken sentences, plain words only, "
    "no lists, symbols or emojis. When the user asks for a recipe, steps or an explanation, "
    "give the whole answer at once in short spoken sentences, without an introduction."
)

# Text to speech (Phase 3): Kokoro-82M through ONNX Runtime
KOKORO_MODEL = MODELS_DIR / "kokoro" / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS_DIR / "kokoro" / "voices-v1.0.bin"
KOKORO_VOICE = "af_heart"
# Which voice speaks: a Piper voice from models/piper (default en_US-lessac-medium,
# CPU, 0.13 s per phrase) or TTS_VOICE=kokoro (GPU, 0.39 s per phrase).
TTS_VOICE = os.environ.get("TTS_VOICE", "en_US-lessac-medium")
PIPER_DIR = MODELS_DIR / "piper"
TTS_SAMPLE_RATE = 24000
TTS_CHUNK_MS = 40           # audio is streamed to the page in 40 ms pieces
FIRST_CLAUSE_MIN_WORDS = 3 # speak the first clause as soon as it has this many words
FIRST_CLAUSE_MAX_WORDS = 5 # ...and cut it here at the latest: the voice needs ~15 ms per word
CLAUSE_MIN_WORDS = 10       # later clauses wait for a sentence end, or this many words

# Transport: binary messages are [type: 1 byte][client time ms: float64][payload]
TYPE_AUDIO = 1
TYPE_VIDEO = 2
TYPE_TTS_AUDIO = 3          # server -> page: [3][send time float64][turn uint32][16-bit PCM, 24 kHz]
HEADER_BYTES = 9
IDLE_TIMEOUT_S = 10         # close a connection that sends nothing for this long
SUMMARY_EVERY_S = 5         # how often to log transport statistics
