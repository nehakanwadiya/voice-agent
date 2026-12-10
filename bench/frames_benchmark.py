"""Phase 2 benchmark: how much does frame filtering save, and what does it lose?

It replays a sequence of camera frames through the live KeyframeBuffer code
at several change thresholds and reports, for each:

  kept           keyframes kept, as a share of all frames
  tokens / min   image tokens the vision model would read per minute if it got
                 every keyframe, against sending every frame (4 fps)
  turn saving    for simulated 3 s turns, tokens of the (up to 3) selected
                 frames against every frame of the turn
  error p50/p95  how different each sharp frame is from the newest kept
                 keyframe at that moment (mean pixel difference, 0-255 on a
                 32x32 grey thumbnail): the detail that filtering throws away
  states kept    (synthetic scene only) how many of the scene's distinct
                 states are matched by the newest keyframe while they last
  blur dropped   (synthetic only) blurry frames rejected / sharp frames
                 wrongly rejected

Two sources:
  python bench/frames_benchmark.py                   a synthetic scene with known events
  python bench/frames_benchmark.py --recording DIR   frames saved by the server
                                                    with RECORD_FRAMES=1
Writes bench/results/frames_results.md and .json.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import KEYFRAME_CHANGE, SELECT_WIDTH  # noqa: E402
from agent.keyframes import (KeyframeBuffer, analyze, difference,  # noqa: E402
                             scaled_size, vision_tokens)

RESULTS_DIR = ROOT / "bench" / "results"
FPS = 4
W, H = 512, 384
THRESHOLDS = [2, 4, 6, 8, 12, 16]
TURN_S, TURN_EVERY_S = 3.0, 6.0
STATE_TOLERANCE = 3.0   # below this mean difference two pictures look the same


# ------------------------------------------------------ synthetic scene ----

def synthetic_scene(seed=7):
    """About 50 s of frames with known events. Returns (jpeg, t, state, blurry) list.

    state is the id of the stable scene the frame belongs to (None while
    something is changing); blurry marks camera-shake frames.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W + 200]
    base = np.stack([90 + 60 * xx / (W + 200), 110 + 40 * yy / H, 130 + 0 * xx], -1)
    base = Image.fromarray(base.astype(np.uint8))
    draw = ImageDraw.Draw(base)
    for x in range(40, W + 200, 120):       # some furniture so panning shows
        draw.rectangle([x, 220, x + 60, 330], fill=(70, 50, 40))
        draw.ellipse([x + 20, 60, x + 70, 110], fill=(200, 200, 180))

    def frame(offset=0, obj=None, obj_x=0, brightness=1.0, blur=0.0):
        img = base.crop((offset, 0, offset + W, H)).copy()
        d = ImageDraw.Draw(img)
        if obj == "cup":
            d.rectangle([obj_x, 150, obj_x + 80, 260], fill=(200, 40, 40))
            d.rectangle([obj_x + 80, 180, obj_x + 100, 230], outline=(200, 40, 40), width=6)
        elif obj == "book":
            d.rectangle([obj_x - 10, 140, obj_x + 120, 270], fill=(40, 70, 200))
            d.line([obj_x + 55, 140, obj_x + 55, 270], fill=(230, 230, 230), width=4)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(img, np.float32) * brightness
        arr += rng.normal(0, 3, arr.shape)            # sensor noise
        out = io.BytesIO()
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=70)
        return out.getvalue()

    plan = []  # (seconds, state, kwargs or callable(progress))
    plan.append((10, "empty desk", lambda p: dict()))
    plan.append((3, None, lambda p: dict(obj="cup", obj_x=int(-100 + 300 * p))))
    plan.append((8, "holding cup", lambda p: dict(obj="cup", obj_x=200)))
    plan.append((1, None, lambda p: dict(obj="cup" if p < 0.5 else "book", obj_x=200)))
    plan.append((6, "holding book", lambda p: dict(obj="book", obj_x=200)))
    plan.append((3, "shake", lambda p: dict(obj="book", obj_x=200, blur=5)))
    plan.append((5, None, lambda p: dict(obj="book", obj_x=200, offset=int(200 * p))))
    plan.append((5, "turned right", lambda p: dict(obj="book", obj_x=200, offset=200)))
    plan.append((2, None, lambda p: dict(obj="book", obj_x=200, offset=200, brightness=1 - 0.35 * p)))
    plan.append((6, "lights dimmed", lambda p: dict(obj="book", obj_x=200, offset=200, brightness=0.65)))

    frames, t = [], 0.0
    for seconds, state, make in plan:
        n = int(seconds * FPS)
        for i in range(n):
            kwargs = make(i / max(n - 1, 1))
            blurry = kwargs.get("blur", 0) > 0
            frames.append((frame(**kwargs), t, None if blurry else state, blurry))
            t += 1 / FPS
    return frames


def recorded(directory: Path):
    rows = [json.loads(line) for line in (directory / "index.jsonl").read_text().splitlines()]
    t0 = rows[0]["t"]
    return [((directory / r["file"]).read_bytes(), r["t"] - t0, None, None) for r in rows]


# ------------------------------------------------------------- replay ----

def replay(frames, threshold):
    buf = KeyframeBuffer(change_threshold=threshold, buffer_seconds=10_000)
    results, errors, state_errors = [], [], {}
    thumbs = [analyze(jpeg)[0] for jpeg, *_ in frames]
    for (jpeg, t, state, _), thumb in zip(frames, thumbs):
        result = buf.add(jpeg, t)
        results.append(result)
        if result != "blurry":
            err = difference(thumb, buf.keyframes[-1].thumb)
            errors.append(err)
            if state and state != "shake":
                state_errors.setdefault(state, []).append(err)

    # Simulated turns: every TURN_EVERY_S seconds a TURN_S long turn ends.
    saved, end = [], TURN_EVERY_S
    duration = frames[-1][1]
    turn_buf = KeyframeBuffer(change_threshold=threshold)
    i = 0
    while end <= duration:
        while i < len(frames) and frames[i][1] <= end:
            turn_buf.add(frames[i][0], frames[i][1])
            i += 1
        _, stats = turn_buf.select(end - TURN_S, end)
        if stats:
            saved.append(stats["tokens_saved_pct"])
        end += TURN_EVERY_S

    width, height = scaled_size(W, H, SELECT_WIDTH)
    per_frame = vision_tokens(width, height)
    kept = buf.counts["keyframes"]   # keyframes stored (a refresh replaces, not adds)
    minutes = len(frames) / FPS / 60
    row = {
        "threshold": threshold,
        "frames": len(frames),
        "kept": kept,
        "kept_pct": round(100 * kept / len(frames), 1),
        "tokens_per_min_kept": round(kept * per_frame / minutes),
        "tokens_per_min_all": round(len(frames) * per_frame / minutes),
        "turn_tokens_saved_pct_avg": round(float(np.mean(saved)), 1) if saved else None,
        "error_p50": round(float(np.percentile(errors, 50)), 2),
        "error_p95": round(float(np.percentile(errors, 95)), 2),
    }
    if state_errors:
        # A state is kept if, during it, the newest keyframe looks the same as
        # what the camera shows (mean difference under STATE_TOLERANCE).
        found = [s for s, errs in state_errors.items() if np.mean(errs) < STATE_TOLERANCE]
        row["states_kept"] = f"{len(found)}/{len(state_errors)}"
        blurry = [r for (_, _, _, b), r in zip(frames, results) if b]
        sharp = [r for (_, _, _, b), r in zip(frames, results) if b is False]
        row["blurry_dropped_pct"] = round(100 * blurry.count("blurry") / len(blurry), 1) if blurry else None
        row["sharp_dropped_pct"] = round(100 * sharp.count("blurry") / len(sharp), 1) if sharp else None
    print(row)
    return row


def markdown(rows, source):
    cols = ["threshold", "kept", "kept_pct", "tokens_per_min_kept", "tokens_per_min_all",
            "turn_tokens_saved_pct_avg", "error_p50", "error_p95"]
    names = ["Change threshold", "Keyframes", "Kept %", "Tokens/min kept", "Tokens/min all frames",
             "Saved per turn %", "Error p50", "Error p95"]
    if "states_kept" in rows[0]:
        cols += ["states_kept", "blurry_dropped_pct", "sharp_dropped_pct"]
        names += ["States kept", "Blurry dropped %", "Sharp dropped %"]
    lines = [f"# Frame filtering benchmark ({source})", "",
             f"{rows[0]['frames']} frames at {FPS} fps. Live setting: change threshold {KEYFRAME_CHANGE}. "
             f"Tokens assume {SELECT_WIDTH} px wide frames at about one token per 32x32 pixels. "
             "Error = mean pixel difference (0-255) between a frame and the newest kept keyframe.", "",
             "| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=Path, help="folder saved with RECORD_FRAMES=1")
    args = parser.parse_args()
    if args.recording:
        frames, source, name = recorded(args.recording), f"recording {args.recording.name}", "frames_recorded"
    else:
        frames, source, name = synthetic_scene(), "synthetic scene", "frames_synthetic"
    rows = [replay(frames, th) for th in THRESHOLDS]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(rows, indent=2))
    md = markdown(rows, source)
    (RESULTS_DIR / f"{name}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
