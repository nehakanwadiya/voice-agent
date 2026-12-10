"""VAD precision benchmark: runs the live VAD code on clips with known answers.

Each speech clip is padded with 1 s before and 1.5 s after, then mixed with
noise at a chosen signal-to-noise ratio (SNR). Because we made the clips, we
know exactly where speech starts and stops, so we can measure:

  onset delay   speech really starts -> speech_start fires
  end delay     speech really stops  -> speech_end fires
  misses        clips where no turn was found
  splits        extra turns inside one sentence (a pause cut it in two)
  false turns   turns where there was no speech

A second test runs one minute of each noise with no speech at all and counts
false triggers per minute, with and without the 250 ms blip filter.

Run:  python bench/vad_benchmark.py      (after bench/make_vad_clips.ps1)
Writes bench/results/vad_results.md and .json. A fixed random seed makes it
repeatable.
"""
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import (END_SILENCE_MS, FRAME_MS, FRAME_SAMPLES,  # noqa: E402
                          MIN_SPEECH_MS, SAMPLE_RATE)
from agent.vad import SileroVAD, TurnDetector  # noqa: E402

SPEECH_DIR = ROOT / "bench" / "data" / "speech"
RESULTS_DIR = ROOT / "bench" / "results"
LEAD_S, TAIL_S = 1.0, 1.5
NOISE_ONLY_S = 60
RNG = np.random.default_rng(1234)


# ------------------------------------------------------------ audio ----

def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def speech_bounds(audio: np.ndarray):
    """First and last 10 ms window louder than -40 dBFS: the true speech span."""
    win = SAMPLE_RATE // 100
    n = len(audio) // win
    rms = np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1))
    loud = np.nonzero(rms > 10 ** (-40 / 20))[0]
    return loud[0] * win / SAMPLE_RATE, (loud[-1] + 1) * win / SAMPLE_RATE


def white(n):
    return RNG.standard_normal(n).astype(np.float32)


def pink(n):
    """1/f noise, like fans and room rumble."""
    spectrum = np.fft.rfft(RNG.standard_normal(n))
    f = np.arange(len(spectrum))
    f[0] = 1
    x = np.fft.irfft(spectrum / np.sqrt(f), n)
    return (x / x.std()).astype(np.float32)


def clicks(n):
    """Keyboard-like clicks: short sharp bursts every 80 to 300 ms."""
    x = np.zeros(n, np.float32)
    burst = (RNG.standard_normal(64) * np.exp(-np.arange(64) / 12)).astype(np.float32)
    i = 0
    while True:
        i += int(RNG.uniform(0.08, 0.3) * SAMPLE_RATE)
        if i + 64 >= n:
            break
        x[i:i + 64] += burst * RNG.uniform(0.5, 1.0)
    return x / (x.std() + 1e-9)


NOISES = {"white": white, "pink": pink, "clicks": clicks}


def mix(speech: np.ndarray, noise_kind, snr_db):
    lead = np.zeros(int(LEAD_S * SAMPLE_RATE), np.float32)
    tail = np.zeros(int(TAIL_S * SAMPLE_RATE), np.float32)
    signal = np.concatenate([lead, speech, tail])
    if noise_kind is None:
        return signal
    on, off = speech_bounds(speech)
    active = speech[int(on * SAMPLE_RATE): int(off * SAMPLE_RATE)]
    speech_rms = np.sqrt(np.mean(active ** 2))
    noise = NOISES[noise_kind](len(signal)) * speech_rms / (10 ** (snr_db / 20))
    return np.clip(signal + noise, -1, 1)


# --------------------------------------------------------------- VAD ----

def probabilities(audio: np.ndarray):
    vad = SileroVAD()
    n = len(audio) // FRAME_SAMPLES
    return [vad(audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]) for i in range(n)]


def turns(probs, min_speech_ms=MIN_SPEECH_MS):
    """Run the live TurnDetector; return (raw_starts, kept turns)."""
    det = TurnDetector(min_speech_ms=min_speech_ms)
    starts, kept = 0, []
    for p in probs:
        ev = det.update(p)
        if ev and ev["type"] == "speech_start":
            starts += 1
        elif ev and ev["type"] == "speech_end":
            kept.append(ev)
    return starts, kept


def frame_end_s(frame):
    """Time at which a decision on this window can be made (its last sample)."""
    return (frame + 1) * FRAME_SAMPLES / SAMPLE_RATE


def frame_start_s(frame):
    return frame * FRAME_SAMPLES / SAMPLE_RATE


def pct(values, q):
    return round(float(np.percentile(values, q))) if values else None


# -------------------------------------------------------------- tests ----

def speech_test(clips):
    conditions = [("clean", None, None)]
    for kind in ("white", "pink"):
        for snr in (20, 10, 5, 0):
            conditions.append((f"{kind} {snr} dB", kind, snr))
    conditions.append(("clicks 10 dB", "clicks", 10))

    rows = []
    for name, kind, snr in conditions:
        onset, end, misses, splits, false_turns = [], [], 0, 0, 0
        for clip in clips:
            audio = mix(clip, kind, snr)
            on, off = speech_bounds(clip)
            on, off = on + LEAD_S, off + LEAD_S
            _, kept = turns(probabilities(audio))
            hits = [t for t in kept
                    if frame_start_s(t["start_frame"]) < off and frame_end_s(t["last_voice_frame"]) > on]
            false_turns += len(kept) - len(hits)
            if not hits:
                misses += 1
                continue
            splits += len(hits) - 1
            onset.append((frame_end_s(hits[0]["start_frame"]) - on) * 1000)
            end.append((frame_end_s(hits[-1]["frame"]) - off) * 1000)
        rows.append({
            "condition": name,
            "clips": len(clips),
            "detected_pct": round(100 * (len(clips) - misses) / len(clips), 1),
            "onset_ms_p50": pct(onset, 50), "onset_ms_p90": pct(onset, 90),
            "end_ms_p50": pct(end, 50), "end_ms_p90": pct(end, 90),
            "splits": splits, "false_turns": false_turns,
        })
        print(rows[-1])
    return rows


def noise_only_test():
    rows = []
    n = NOISE_ONLY_S * SAMPLE_RATE
    for kind, fn in NOISES.items():
        for level_db in (-40, -30, -20):
            audio = fn(n) * 10 ** (level_db / 20)
            probs = probabilities(np.clip(audio, -1, 1))
            starts, kept = turns(probs)
            _, kept_no_filter = turns(probs, min_speech_ms=0)
            rows.append({
                "noise": kind, "level_dbfs": level_db,
                "raw_triggers_per_min": round(starts * 60 / NOISE_ONLY_S, 1),
                "false_turns_per_min_no_filter": round(len(kept_no_filter) * 60 / NOISE_ONLY_S, 1),
                "false_turns_per_min": round(len(kept) * 60 / NOISE_ONLY_S, 1),
            })
            print(rows[-1])
    return rows


def write_markdown(speech_rows, noise_rows, n_clips):
    lines = [
        "# VAD benchmark",
        "",
        f"Silero VAD (ONNX, CPU), {FRAME_MS} ms windows, speech threshold 0.5, "
        f"end of turn after {END_SILENCE_MS} ms of silence, turns under {MIN_SPEECH_MS} ms ignored. "
        f"{n_clips} synthetic speech clips (Windows voices) with known start and end.",
        "Onset delay includes the 32 ms it takes to fill one window. "
        "End delay is measured from the real end of speech, so it includes the 200 ms silence rule.",
        "",
        "## Speech clips",
        "",
        "| Condition | Detected | Onset p50 / p90 (ms) | End p50 / p90 (ms) | Splits | False turns |",
        "|---|---|---|---|---|---|",
    ]
    for r in speech_rows:
        lines.append(f"| {r['condition']} | {r['detected_pct']}% | {r['onset_ms_p50']} / {r['onset_ms_p90']} "
                     f"| {r['end_ms_p50']} / {r['end_ms_p90']} | {r['splits']} | {r['false_turns']} |")
    lines += [
        "",
        f"## Noise only ({NOISE_ONLY_S} s each, no speech)",
        "",
        "| Noise | Level (dBFS) | Raw triggers / min | False turns / min, no blip filter | False turns / min, with filter |",
        "|---|---|---|---|---|",
    ]
    for r in noise_rows:
        lines.append(f"| {r['noise']} | {r['level_dbfs']} | {r['raw_triggers_per_min']} "
                     f"| {r['false_turns_per_min_no_filter']} | {r['false_turns_per_min']} |")
    return "\n".join(lines) + "\n"


def main():
    paths = sorted(SPEECH_DIR.glob("*.wav"))
    if not paths:
        sys.exit("No clips found. Run: powershell -ExecutionPolicy Bypass -File bench\\make_vad_clips.ps1")
    clips = [load_wav(p) for p in paths]
    speech_rows = speech_test(clips)
    noise_rows = noise_only_test()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "vad_results.json").write_text(json.dumps(
        {"speech": speech_rows, "noise_only": noise_rows}, indent=2))
    md = write_markdown(speech_rows, noise_rows, len(clips))
    (RESULTS_DIR / "vad_results.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
