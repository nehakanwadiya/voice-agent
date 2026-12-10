"""Phase 3 benchmark: time to first audio byte (TTFAB) and visual-verbal accuracy.

It acts like the browser: connects to the running server, streams camera
frames of a test picture at 4 fps and a spoken question in real time, then
waits for the spoken answer. Each test picture has a known right answer, so
the reply is scored by keyword. Every run uses a fresh connection, so no
conversation history carries over.

Times are measured from t0, the moment the question audio really ends
(the server's last voiced audio window):
    end of turn  - voice detector decides the user has finished
    transcript   - final speech-to-text ready
    first token  - the vision model's first word
    first clause - first speakable phrase ready
    TTFAB        - first audio byte received by this client

Run (server already running):
    powershell -ExecutionPolicy Bypass -File bench\\make_questions.ps1   (once)
    python bench/ttfab_benchmark.py --repeats 3
Writes bench/results/ttfab_<model>.md and .json.
"""
import argparse
import asyncio
import io
import json
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = ROOT / "bench" / "data" / "questions"
RESULTS_DIR = ROOT / "bench" / "results"
W, H = 512, 384
FPS = 4
TYPE_AUDIO, TYPE_VIDEO, TYPE_TTS_AUDIO = 1, 2, 3


# ---------------------------------------------------------- test pictures ----

def font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def canvas():
    img = Image.new("RGB", (W, H), (235, 232, 225))
    return img, ImageDraw.Draw(img)


def red_square():
    img, d = canvas(); d.rectangle([166, 102, 346, 282], fill=(210, 30, 30)); return img


def three_circles():
    img, d = canvas()
    for x in (90, 256, 422):
        d.ellipse([x - 55, 137, x + 55, 247], fill=(40, 70, 200))
    return img


def word_card():
    img, d = canvas()
    d.rectangle([96, 112, 416, 272], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    d.text((256, 192), "HELLO", fill=(0, 0, 0), font=font(72), anchor="mm"); return img


def triangle():
    img, d = canvas(); d.polygon([(256, 70), (390, 310), (122, 310)], fill=(30, 160, 60)); return img


def number():
    img, d = canvas(); d.text((256, 192), "42", fill=(20, 20, 20), font=font(160), anchor="mm"); return img


def arrow():
    img, d = canvas()
    d.rectangle([110, 172, 330, 212], fill=(20, 20, 20))
    d.polygon([(330, 122), (420, 192), (330, 262)], fill=(20, 20, 20)); return img


def purple_circle():
    img, d = canvas(); d.ellipse([156, 92, 356, 292], fill=(130, 40, 170)); return img


def circle_left_square_right():
    img, d = canvas()
    d.ellipse([60, 122, 200, 262], fill=(200, 120, 20))
    d.rectangle([312, 122, 452, 262], fill=(20, 120, 200)); return img


CASES = [  # (name, picture, accepted keywords) in the order of make_questions.ps1
    ("square colour", red_square, ["red"]),
    ("count circles", three_circles, ["three", "3"]),
    ("read word", word_card, ["hello"]),
    ("shape", triangle, ["triangle"]),
    ("read number", number, ["42", "forty-two", "forty two"]),
    ("arrow direction", arrow, ["right"]),
    ("circle colour", purple_circle, ["purple", "violet"]),
    ("left shape", circle_left_square_right, ["circle"]),
]


def jpeg_frames(picture, n, seed):
    """n slightly noisy JPEG frames of the picture, like a real camera."""
    rng = np.random.default_rng(seed)
    base = np.asarray(picture(), np.float32)
    frames = []
    for _ in range(n):
        noisy = np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)
        out = io.BytesIO()
        Image.fromarray(noisy).save(out, "JPEG", quality=70)
        frames.append(out.getvalue())
    return frames


# ------------------------------------------------------------------ run ----

def packet(kind, payload):
    return bytes([kind]) + struct.pack("<d", time.time() * 1000) + payload


async def run_case(url, question_pcm, frames, timeout_s=30):
    """Stream one question with its pictures; return the server's result."""
    lead = bytes(int(1.5 * 16000) * 2)     # 1.5 s silence before
    tail = bytes(int(4.0 * 16000) * 2)     # keep streaming silence after
    audio = lead + question_pcm + tail
    result = {"first_audio_ms": None}
    done = asyncio.Event()

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "reconnects": 0}))

        async def reader():
            t0_ms = None
            async for msg in ws:
                if isinstance(msg, bytes):
                    if msg[0] == TYPE_TTS_AUDIO and result["first_audio_ms"] is None and t0_ms:
                        result["first_audio_ms"] = round(time.time() * 1000 - t0_ms)
                    continue
                msg = json.loads(msg)
                if msg["type"] == "response_start":
                    t0_ms = msg["t0_ms"]
                elif msg["type"] == "response_done":
                    result.update(reply=msg["reply"], timings=msg["timings"])
                    done.set()

        reader_task = asyncio.create_task(reader())
        start = time.perf_counter()
        frame_every = 16000 // FPS * 2      # bytes of audio between frames
        sent = 0
        for i in range(0, len(audio), 1024):
            # Real-time pacing on a fixed schedule, so the server sees no gaps.
            target = start + (i // 1024) * 0.032
            await asyncio.sleep(max(0.0, target - time.perf_counter()))
            await ws.send(packet(TYPE_AUDIO, audio[i:i + 1024]))
            if i // frame_every >= sent:
                await ws.send(packet(TYPE_VIDEO, frames[sent % len(frames)]))
                sent += 1
            if done.is_set():
                break
        try:
            await asyncio.wait_for(done.wait(), timeout_s)
        except asyncio.TimeoutError:
            result["error"] = "no answer"
        reader_task.cancel()
    return result


def summarise(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return round(float(np.percentile(values, 50))), round(float(np.percentile(values, 90)))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--label", default=None, help="name for the results files")
    args = parser.parse_args()

    runs = []
    for repeat in range(args.repeats):
        for index, (name, picture, keywords) in enumerate(CASES):
            path = QUESTIONS_DIR / f"q{index:02d}.wav"
            if not path.exists():
                sys.exit("Questions missing. Run: powershell -ExecutionPolicy Bypass -File bench\\make_questions.ps1")
            with wave.open(str(path)) as w:
                pcm = w.readframes(w.getnframes())
            result = await run_case(args.url, pcm, jpeg_frames(picture, 8, seed=repeat * 100 + index))
            reply = result.get("reply", "")
            correct = any(k in reply.lower() for k in keywords)
            row = {"case": name, "repeat": repeat, "reply": reply, "correct": correct,
                   "ttfab_client_ms": result.get("first_audio_ms"), **result.get("timings", {})}
            if "error" in result:
                row["error"] = result["error"]
            runs.append(row)
            print(f"{name:16} {'OK ' if correct else 'BAD'} ttfab={row['ttfab_client_ms']} ms  {reply[:80]}")
            await asyncio.sleep(1.0)

    model = args.label or "run"
    stages = [("End of turn decided", "end_of_turn_ms"), ("Transcript ready", "stt_final_ms"),
              ("Frames ready", "frames_ready_ms"), ("First token", "vlm_first_token_ms"),
              ("First clause", "first_clause_ms"), ("First audio sent (server)", "first_audio_ms"),
              ("First audio received (TTFAB)", "ttfab_client_ms")]
    accuracy = round(100 * sum(r["correct"] for r in runs) / len(runs), 1)
    lines = [f"# TTFAB benchmark: {model}", "",
             f"{len(runs)} runs ({len(CASES)} test pictures x {args.repeats}). "
             "All times in ms after t0, the end of the user's real speech.", "",
             "| Stage | p50 | p90 |", "|---|---|---|"]
    for label, key in stages:
        p50, p90 = summarise([r.get(key) for r in runs])
        lines.append(f"| {label} | {p50} | {p90} |")
    tts = summarise([r.get("tts_first_synth_ms") for r in runs])
    lines += ["", f"First Kokoro synthesis took p50 {tts[0]} / p90 {tts[1]} ms.", "",
              f"## Visual-verbal accuracy: {accuracy}%", "",
              "| Test | Correct | Example answer |", "|---|---|---|"]
    for name, _, _ in CASES:
        case_runs = [r for r in runs if r["case"] == name]
        ok = sum(r["correct"] for r in case_runs)
        lines.append(f"| {name} | {ok}/{len(case_runs)} | {case_runs[0]['reply'][:90]} |")
    md = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"ttfab_{model}.json").write_text(json.dumps(runs, indent=2))
    (RESULTS_DIR / f"ttfab_{model}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    asyncio.run(main())
