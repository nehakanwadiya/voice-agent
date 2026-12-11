"""Phase 4 benchmark: barge-in, how fast Echo goes quiet when you talk over her.

It acts like the browser: it asks Echo to describe a test picture, plays the
spoken answer on a simulated speaker (real time, from the first audio byte),
and part way through the answer starts speaking an interruption ("Wait,
stop."). Every run uses a fresh connection.

Measured on this client's clock, from the true start of the interruption
(the first audible sample of the clip, not the end of its 32 ms window):
    detected   - the server's voice detector fired (the onset it reports)
    stop       - the "barge_in" stop message arrived; a real page silences
                 the speaker within one 5 ms audio block of this
    leaked     - speech audio of the interrupted answer that still arrived
                 after the stop message (should be 0)
The live page also reports its own measured stop time (barge_in_stopped
events in logs/events.jsonl), which adds the speaker's output latency.

Run (server already running):
    powershell -ExecutionPolicy Bypass -File bench\\make_bargein_clips.ps1   (once)
    python bench/bargein_benchmark.py --runs 20
Writes bench/results/bargein_<label>.md and .json.
"""
import argparse
import asyncio
import json
import random
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ttfab_benchmark import CASES, jpeg_frames  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "bench" / "data" / "bargein"
RESULTS_DIR = ROOT / "bench" / "results"
TYPE_AUDIO, TYPE_VIDEO, TYPE_TTS_AUDIO = 1, 2, 3
PACKET = 1024            # 512 samples = 32 ms, like the page
TTS_RATE = 24000


def read_pcm(path):
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def first_sound(pcm: bytes) -> int:
    """Index of the first audible sample (10 ms energy above 5% of the peak)."""
    x = np.frombuffer(pcm, np.int16).astype(np.float32)
    level = np.sqrt(np.convolve(x ** 2, np.ones(160) / 160, mode="same"))
    return int(np.argmax(level > 0.05 * level.max()))


def packet(kind, payload, t_ms):
    return bytes([kind]) + struct.pack("<d", t_ms) + payload


async def run_once(url, question, interrupt, frames, interrupt_after_ms, timeout_s=25):
    onset_sample = first_sound(interrupt)
    onset_packet = onset_sample // 512
    r = {"interrupt_after_ms": interrupt_after_ms}
    state = {"first_tts": None, "tts_s": 0.0, "answer_turn": None, "stop_at": None,
             "leaked": 0, "stopped_turn": None, "onset_ms": None}

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "reconnects": 0}))

        async def reader():
            async for msg in ws:
                now = time.time() * 1000
                if isinstance(msg, bytes):
                    if msg[0] != TYPE_TTS_AUDIO:
                        continue
                    turn = struct.unpack_from("<I", msg, 9)[0]
                    if turn == state["stopped_turn"]:
                        state["leaked"] += 1
                        continue
                    if turn != state["answer_turn"]:          # a new answer starts playing
                        state.update(answer_turn=turn, first_tts=now, tts_s=0.0)
                    state["tts_s"] += (len(msg) - 13) / 2 / TTS_RATE
                    continue
                msg = json.loads(msg)
                if msg["type"] == "barge_in" and state["onset_ms"] is None:
                    r["false_barge_ins"] = r.get("false_barge_ins", 0) + 1   # before we interrupted
                elif msg["type"] == "barge_in" and state["stop_at"] is None:
                    state["stop_at"] = now
                    state["stopped_turn"] = msg["answer_turn"]
                    r["server_onset_ms"] = msg["onset_ms"]
                    position = (now - state["first_tts"]) / 1000 if state["first_tts"] else 0
                    r["was_playing"] = position < state["tts_s"]

        reader_task = asyncio.create_task(reader())
        silence = bytes(PACKET)
        script = [question[i:i + PACKET] for i in range(0, len(question), PACKET)]
        script = [silence] * 47 + script                 # 1.5 s silence, then the question
        clip = [interrupt[i:i + PACKET].ljust(PACKET, b"\0") for i in range(0, len(interrupt), PACKET)]
        start = time.perf_counter()
        n = sent_frames = 0
        interrupt_i = None
        while True:
            target = start + n * 0.032
            await asyncio.sleep(max(0.0, target - time.perf_counter()))
            now_ms = time.time() * 1000
            if n < len(script):
                data = script[n]
            elif interrupt_i is None:
                data = silence
                if state["first_tts"] and now_ms - state["first_tts"] >= interrupt_after_ms:
                    interrupt_i = 0
                elif time.perf_counter() - start > timeout_s:
                    r["error"] = "no answer to interrupt"
                    break
            if interrupt_i is not None:
                if interrupt_i < len(clip):
                    data = clip[interrupt_i]
                    if interrupt_i == onset_packet:
                        # True onset: the sound starts this many samples before the packet ends.
                        state["onset_ms"] = now_ms - (512 - onset_sample % 512) / 16
                else:
                    data = silence
                interrupt_i += 1
                if interrupt_i > len(clip) + 40:         # 1.3 s after the clip: done
                    break
            await ws.send(packet(TYPE_AUDIO, data, now_ms))
            if n % 8 == 0:                               # 4 fps camera
                await ws.send(packet(TYPE_VIDEO, frames[sent_frames % len(frames)], now_ms))
                sent_frames += 1
            n += 1
        await asyncio.sleep(0.3)
        reader_task.cancel()

    onset = state["onset_ms"]
    if state["stop_at"] and onset:
        r["detected_ms"] = round(r["server_onset_ms"] - onset)
        r["stop_ms"] = round(state["stop_at"] - onset)
    elif "error" not in r:
        r["error"] = "no barge-in"
    r["leaked_packets"] = state["leaked"]
    return r


def pct(values, q):
    return round(float(np.percentile(values, q))) if values else None


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--label", default="run")
    args = parser.parse_args()
    if not (CLIPS / "question.wav").exists():
        sys.exit("Clips missing. Run: powershell -ExecutionPolicy Bypass -File bench\\make_bargein_clips.ps1")
    question = read_pcm(CLIPS / "question.wav")
    interrupts = [read_pcm(p) for p in sorted(CLIPS.glob("interrupt_*.wav"))]
    rng = random.Random(7)

    runs = []
    for i in range(args.runs):
        name, picture, _ = CASES[i % len(CASES)]
        after = rng.randint(300, 1500)
        r = await run_once(args.url, question, interrupts[i % len(interrupts)],
                           jpeg_frames(picture, 8, seed=i), after)
        r["picture"] = name
        runs.append(r)
        print(f"run {i + 1:2}: interrupt {after:4} ms into the answer -> "
              f"detected {r.get('detected_ms')} ms, stop {r.get('stop_ms')} ms, "
              f"playing={r.get('was_playing')}, leaked={r['leaked_packets']} {r.get('error', '')}")
        await asyncio.sleep(1.0)

    ok = [r for r in runs if "stop_ms" in r and r.get("was_playing")]
    stops = [r["stop_ms"] for r in ok]
    detected = [r["detected_ms"] for r in ok]
    lines = [f"# Barge-in benchmark: {args.label}", "",
             f"{len(runs)} interruptions, {len(ok)} while Echo was speaking. Times in ms from the "
             "first audible sample of the interruption.", "",
             "| Stage | p50 | p90 | max |", "|---|---|---|---|",
             f"| Voice detector fired | {pct(detected, 50)} | {pct(detected, 90)} | {max(detected) if detected else None} |",
             f"| Stop message at the page | {pct(stops, 50)} | {pct(stops, 90)} | {max(stops) if stops else None} |",
             "",
             f"Under 150 ms: {sum(s < 150 for s in stops)}/{len(stops)}. "
             f"Speech packets that leaked after the stop: {sum(r['leaked_packets'] for r in runs)}. "
             f"Failed runs: {sum('error' in r for r in runs)}.",
             "", "A real page then silences the speaker within one 5 ms audio block, plus the "
             "speaker's own output latency (measured live as barge_in_stopped)."]
    md = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"bargein_{args.label}.json").write_text(json.dumps(runs, indent=2))
    (RESULTS_DIR / f"bargein_{args.label}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    asyncio.run(main())
