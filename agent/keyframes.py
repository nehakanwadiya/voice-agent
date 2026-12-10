"""Visual buffering: keep only the camera frames that add something new.

For every incoming frame:
  1. make a 32x32 grey thumbnail and a sharpness score (variance of a
     Laplacian filter: blurry pictures have weak edges, so a low score);
  2. drop it if it is much blurrier than the recent frames;
  3. keep it as a keyframe only if it differs enough from the last keyframe;
  4. when the view becomes still again after a change, refresh the keyframe
     so it shows the settled scene, not a half-way moment of the movement.
Keyframes live in a ring buffer covering the last BUFFER_SECONDS.

At the end of a turn, select() returns the newest sharp frame plus up to two
keyframes from the turn that are the most different from it and from each
other, resized to SELECT_WIDTH. Everything here is plain numpy + Pillow and
runs in a worker thread, off the event loop.
"""
import io
import math
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import (BLUR_RATIO, BUFFER_SECONDS, KEYFRAME_CHANGE, SELECT_MAX,
                     SELECT_MIN_DIFF, SELECT_WIDTH, SETTLE_DIFF, STABLE_DIFF, TOKEN_PATCH_PX,
                     TURN_LOOKBACK_S)

REPLACE_WITHIN_S = 1.5   # a settled frame replaces a keyframe this recent


@dataclass
class Frame:
    t: float               # arrival time (monotonic seconds)
    jpeg: bytes
    width: int
    height: int
    thumb: np.ndarray      # 32x32 grey, float32 0-255
    sharpness: float


def analyze(jpeg: bytes):
    """Return (thumbnail, sharpness, width, height) for one JPEG."""
    img = Image.open(io.BytesIO(jpeg)).convert("L")
    small = np.asarray(img.resize((160, 120), Image.BILINEAR), dtype=np.float32)
    lap = (4 * small[1:-1, 1:-1] - small[:-2, 1:-1] - small[2:, 1:-1]
           - small[1:-1, :-2] - small[1:-1, 2:])
    thumb = np.asarray(img.resize((32, 32), Image.BOX), dtype=np.float32)
    return thumb, float(lap.var()), img.width, img.height


def difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two thumbnails, 0 (same) to 255."""
    return float(np.mean(np.abs(a - b)))


def vision_tokens(width: int, height: int) -> int:
    """Estimated image tokens for Qwen3-VL (one per 32x32 patch)."""
    return math.ceil(width / TOKEN_PATCH_PX) * math.ceil(height / TOKEN_PATCH_PX)


def scaled_size(width: int, height: int, target_width: int = SELECT_WIDTH):
    return target_width, round(height * target_width / width)


def resize_jpeg(jpeg: bytes, target_width: int = SELECT_WIDTH) -> bytes:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    img = img.resize(scaled_size(img.width, img.height, target_width), Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=85)
    return out.getvalue()


class KeyframeBuffer:
    def __init__(self, change_threshold=KEYFRAME_CHANGE, blur_ratio=BLUR_RATIO,
                 buffer_seconds=BUFFER_SECONDS, select_min_diff=SELECT_MIN_DIFF):
        self.change_threshold = change_threshold
        self.select_min_diff = select_min_diff
        self.blur_ratio = blur_ratio
        self.buffer_seconds = buffer_seconds
        self.keyframes = deque()            # Frame, oldest first
        self.arrivals = deque()             # arrival time of every analysed frame
        self.latest = None                  # newest sharp frame (keyframe or not)
        self.previous_thumb = None          # thumbnail of the frame before
        self.sharpness_history = deque(maxlen=20)
        self.lock = threading.Lock()        # add() and select() run in threads
        self.counts = {"analysed": 0, "blurry": 0, "keyframes": 0}

    def add(self, jpeg: bytes, t: float) -> str:
        """Analyse one frame. Returns "keyframe", "settled", "similar" or "blurry"."""
        thumb, sharpness, width, height = analyze(jpeg)
        with self.lock:
            self.counts["analysed"] += 1
            self.arrivals.append(t)
            self._forget_before(t - self.buffer_seconds)

            history = self.sharpness_history
            blurry = len(history) >= 5 and sharpness < self.blur_ratio * float(np.median(history))
            history.append(sharpness)
            if blurry:
                self.counts["blurry"] += 1
                return "blurry"

            frame = Frame(t, jpeg, width, height, thumb, sharpness)
            self.latest = frame
            still = (self.previous_thumb is not None
                     and difference(thumb, self.previous_thumb) < STABLE_DIFF)
            self.previous_thumb = thumb

            last = self.keyframes[-1] if self.keyframes else None
            if last is None or difference(thumb, last.thumb) >= self.change_threshold:
                self.keyframes.append(frame)
                self.counts["keyframes"] += 1
                return "keyframe"
            if still and difference(thumb, last.thumb) >= SETTLE_DIFF:
                # The view has settled somewhere a bit different from the last
                # keyframe (often caught mid-movement): refresh it.
                if t - last.t < REPLACE_WITHIN_S:
                    self.keyframes[-1] = frame
                else:
                    self.keyframes.append(frame)
                    self.counts["keyframes"] += 1
                return "settled"
            return "similar"

    def _forget_before(self, cutoff: float):
        while self.keyframes and self.keyframes[0].t < cutoff:
            self.keyframes.popleft()
        while self.arrivals and self.arrivals[0] < cutoff:
            self.arrivals.popleft()

    def take_counts(self):
        with self.lock:
            counts = dict(self.counts)
            for key in self.counts:
                self.counts[key] = 0
        return counts

    def select(self, start_t: float, end_t: float, max_frames: int = SELECT_MAX):
        """Pick frames for a turn that ran from start_t to end_t.

        Returns (frames, stats). frames are (Frame, resized jpeg) pairs in time
        order. stats compares the cost with sending every frame of the turn.
        """
        with self.lock:
            if self.latest is None:
                return [], {}
            window_start = start_t - TURN_LOOKBACK_S
            newest = self.latest
            candidates = [k for k in self.keyframes
                          if window_start <= k.t <= end_t and k is not newest]
            frames_in_turn = sum(1 for t in self.arrivals if window_start <= t <= end_t)
            keyframes_in_turn = sum(1 for k in self.keyframes if window_start <= k.t <= end_t)

            # Greedy "farthest first": each pick is the keyframe least like
            # anything already picked, so the set covers what changed.
            chosen = [newest]
            while len(chosen) < max_frames and candidates:
                best = max(candidates, key=lambda c: min(difference(c.thumb, p.thumb) for p in chosen))
                if min(difference(best.thumb, p.thumb) for p in chosen) < self.select_min_diff:
                    break  # nothing left that is really different
                chosen.append(best)
                candidates.remove(best)
            chosen.sort(key=lambda f: f.t)

        width, height = scaled_size(newest.width, newest.height)
        per_frame = vision_tokens(width, height)
        tokens_selected = per_frame * len(chosen)
        tokens_all = per_frame * max(frames_in_turn, len(chosen))
        stats = {
            "frames_in_turn": frames_in_turn,
            "keyframes_in_turn": keyframes_in_turn,
            "selected": len(chosen),
            "tokens_selected": tokens_selected,
            "tokens_all_frames": tokens_all,
            "tokens_saved_pct": round(100 * (1 - tokens_selected / tokens_all), 1) if tokens_all else 0.0,
        }
        return [(f, resize_jpeg(f.jpeg)) for f in chosen], stats
