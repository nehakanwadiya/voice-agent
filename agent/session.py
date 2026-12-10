"""One browser connection, split into independent tasks joined by queues.

    receive_loop  (ingestion)  WebSocket -> audio queue / frame slot / control
    vad_loop      (inference)  audio queue -> turn events -> transcriber jobs
    Transcriber   (inference)  jobs -> text
    vision_loop   (inference)  newest frame -> keyframe buffer
    select_frames (inference)  end of turn -> up to 3 frames for the model
    sender_loop   (rendering)  out queue -> WebSocket -> page
    summary_loop  (metrics)    transport and vision statistics every few seconds

No task waits on another directly: a slow transcription never stops audio
from being received or the voice detector from running.
"""
import asyncio
import base64
import json
import os
import struct
import time
from collections import deque

import numpy as np
from fastapi import WebSocket

from .config import (FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, HEADER_BYTES,
                     IDLE_TIMEOUT_S, LOG_DIR, PARTIAL_EVERY_SAMPLES,
                     PREROLL_FRAMES, SUMMARY_EVERY_S, TYPE_AUDIO, TYPE_VIDEO)
from . import llm
from .events import log_event
from .frames import FrameStore
from .keyframes import KeyframeBuffer
from .responder import Responder
from .stt import Transcriber
from .vad import SileroVAD, TurnDetector

LATEST_FRAME = LOG_DIR / "latest.jpg"
TURN_FRAMES_DIR = LOG_DIR / "turns"
# Set RECORD_FRAMES=1 to save every analysed frame for bench/frames_benchmark.py
RECORD_FRAMES = os.environ.get("RECORD_FRAMES") == "1"


class Session:
    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.audio_q = asyncio.Queue()     # (pcm bytes, arrival time)
        self.out_q = asyncio.Queue()       # dicts to send to the page
        self.frames = FrameStore()
        self.transcriber = Transcriber(self.out_q)
        self.keyframes = KeyframeBuffer()
        self.responder = Responder(self.out_q)
        self.frame_ready = asyncio.Event()  # set when a new frame is in the slot
        self.turn_tasks = set()             # running frame selections
        self.session_id = time.strftime("%Y%m%d-%H%M%S")
        self.record_dir = LOG_DIR / "recordings" / self.session_id if RECORD_FRAMES else None

        # Statistics for the current summary window.
        self.audio_msgs = 0
        self.audio_delays_ms = []          # browser send -> server receive
        self.max_audio_backlog = 0         # most audio messages waiting for VAD
        self.last_audio_client_ms = None
        self.max_audio_gap_ms = 0.0        # longest pause between audio messages
        self.client_stats = {}             # what the page reports in pings
        self.analyse_ms = []               # time to analyse one frame

    # ------------------------------------------------------------ run ----

    async def run(self):
        log_event("connected")
        tasks = [
            asyncio.create_task(self.vad_loop()),
            asyncio.create_task(self.transcriber.run()),
            asyncio.create_task(self.sender_loop()),
            asyncio.create_task(self.summary_loop()),
            asyncio.create_task(self.vision_loop()),
        ]
        try:
            await self.receive_loop()
        finally:
            for task in tasks + list(self.turn_tasks):
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.responder.close()
            log_event("disconnected")

    # ------------------------------------------------------ ingestion ----

    async def receive_loop(self):
        while True:
            try:
                message = await asyncio.wait_for(self.ws.receive(), IDLE_TIMEOUT_S)
            except asyncio.TimeoutError:
                log_event("idle_timeout", seconds=IDLE_TIMEOUT_S)
                await self.ws.close()
                return
            if message["type"] == "websocket.disconnect":
                return

            if message.get("text") is not None:
                await self.handle_control(json.loads(message["text"]))
                continue

            data = message["bytes"]
            if len(data) < HEADER_BYTES:
                continue
            kind = data[0]
            (client_ms,) = struct.unpack_from("<d", data, 1)
            payload = data[HEADER_BYTES:]
            now = time.monotonic()

            if kind == TYPE_AUDIO:
                self.audio_msgs += 1
                # Same machine, same clock: this is the real transport delay.
                self.audio_delays_ms.append(time.time() * 1000 - client_ms)
                if self.last_audio_client_ms is not None:
                    gap = client_ms - self.last_audio_client_ms
                    self.max_audio_gap_ms = max(self.max_audio_gap_ms, gap)
                self.last_audio_client_ms = client_ms
                self.audio_q.put_nowait((payload, now))
            elif kind == TYPE_VIDEO:
                self.frames.put(payload)   # replaces any frame not yet analysed
                self.frame_ready.set()

    async def handle_control(self, msg: dict):
        kind = msg.get("type")
        if kind == "ping":
            # Echo the page's timestamp so it can measure the round trip.
            self.client_stats = msg.get("stats", {})
            await self.out_q.put({"type": "pong", "t": msg.get("t")})
        elif kind == "hello":
            log_event("client_hello", reconnects=msg.get("reconnects", 0),
                      reconnect_ms=msg.get("reconnect_ms"))
        elif kind == "playback_started":
            # The page started playing the answer. Same clock as t0 (one machine).
            log_event("playback_started", turn=msg.get("turn"),
                      received_after_t0_ms=round(msg["received_ms"] - msg["t0_ms"]),
                      heard_after_t0_ms=round(msg["played_ms"] - msg["t0_ms"]))

    # ------------------------------------------------------ inference ----

    async def vad_loop(self):
        vad = SileroVAD()
        detector = TurnDetector()
        buffer = bytearray()
        preroll = deque(maxlen=PREROLL_FRAMES)  # audio from just before speech
        turn_audio = []                         # every frame of the current turn
        turn = 0
        new_samples = 0
        last_voice_t = 0.0                      # monotonic clock
        last_voice_wall = 0.0                   # wall clock, to compare with the page
        speech_start_t = 0.0

        while True:
            payload, _ = await self.audio_q.get()
            self.max_audio_backlog = max(self.max_audio_backlog, self.audio_q.qsize())
            buffer.extend(payload)

            while len(buffer) >= FRAME_BYTES:
                chunk = bytes(buffer[:FRAME_BYTES])
                del buffer[:FRAME_BYTES]
                frame = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                event = detector.update(vad(frame))
                now = time.monotonic()

                if event and event["type"] == "speech_start":
                    turn += 1
                    last_voice_t = speech_start_t = now
                    turn_audio = list(preroll) + [frame]
                    new_samples = 0
                    log_event("speech_start", turn=turn)
                    await self.out_q.put({"type": "speech_start", "turn": turn})

                elif detector.speaking:
                    # Inside a turn: keep the audio, update live text now and then.
                    turn_audio.append(frame)
                    new_samples += FRAME_SAMPLES
                    if detector.last_voice_frame == detector.frame:
                        last_voice_t = now
                        last_voice_wall = time.time()
                    if new_samples >= PARTIAL_EVERY_SAMPLES and \
                            self.transcriber.request_partial(turn, np.concatenate(turn_audio)):
                        new_samples = 0

                elif event:  # speech_end or speech_discarded
                    turn_audio.append(frame)
                    voiced_ms = (event["last_voice_frame"] - event["start_frame"] + 1) * FRAME_MS
                    preroll.clear()
                    log_event(event["type"], turn=turn, voiced_ms=voiced_ms,
                              last_voice_t=round(last_voice_t, 4),
                              decided_after_ms=round((now - last_voice_t) * 1000))
                    await self.out_q.put({"type": event["type"], "turn": turn,
                                          "duration_ms": voiced_ms})
                    if event["type"] == "speech_end":
                        task = asyncio.create_task(self.handle_turn(
                            turn, np.concatenate(turn_audio), speech_start_t,
                            last_voice_t, last_voice_wall))
                        self.turn_tasks.add(task)
                        task.add_done_callback(self.turn_tasks.discard)

                else:  # silence between turns
                    preroll.append(frame)

    async def vision_loop(self):
        """Analyse the newest frame whenever one arrives.

        If analysis falls behind, frames that arrived meanwhile were already
        replaced in the one-slot FrameStore: stale frames are skipped, never
        queued.
        """
        while True:
            await self.frame_ready.wait()
            self.frame_ready.clear()
            jpeg, t = self.frames.latest, self.frames.latest_t
            started = time.perf_counter()
            result = await asyncio.to_thread(self.keyframes.add, jpeg, t)
            self.analyse_ms.append((time.perf_counter() - started) * 1000)
            if self.record_dir is not None:
                await asyncio.to_thread(self._record, jpeg, t, result)

    def _record(self, jpeg: bytes, t: float, result: str):
        self.record_dir.mkdir(parents=True, exist_ok=True)
        name = f"{t:.3f}.jpg"
        (self.record_dir / name).write_bytes(jpeg)
        with (self.record_dir / "index.jsonl").open("a") as f:
            f.write(json.dumps({"t": t, "file": name, "live_result": result}) + "\n")

    async def handle_turn(self, turn, audio, start_t, t0, t0_wall):
        """The user finished a turn: transcribe it, pick frames, then answer.

        Transcription (GPU) and frame selection (CPU) run at the same time.
        t0 is when the user really stopped speaking; every stage is timed from it.
        """
        text_future = self.transcriber.request_final(turn, audio, t0)
        frames_task = asyncio.create_task(self.select_frames(turn, start_t, t0))
        marks = {"end_of_turn_ms": round((time.monotonic() - t0) * 1000)}
        text = await text_future
        marks["stt_final_ms"] = round((time.monotonic() - t0) * 1000)
        images = await frames_task
        marks["frames_ready_ms"] = round((time.monotonic() - t0) * 1000)
        if not text:
            log_event("turn_skipped", turn=turn, reason="empty transcript")
            return
        if not llm.available:
            log_event("turn_skipped", turn=turn, reason="vision model not available")
            return
        self.responder.start(turn, text, images, t0, t0_wall, marks)

    async def select_frames(self, turn: int, start_t: float, end_t: float) -> list:
        """At the end of a turn, pick the frames the vision model will see."""
        started = time.perf_counter()
        frames, stats = await asyncio.to_thread(self.keyframes.select, start_t, end_t)
        if not frames:
            return []
        select_ms = round((time.perf_counter() - started) * 1000, 1)
        log_event("frames_selected", turn=turn, select_ms=select_ms, **stats)

        TURN_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        images = []
        for i, (_, jpeg) in enumerate(frames):
            path = TURN_FRAMES_DIR / f"{self.session_id}_turn{turn}_{i + 1}.jpg"
            await asyncio.to_thread(path.write_bytes, jpeg)
            images.append("data:image/jpeg;base64," + base64.b64encode(jpeg).decode())
        await self.out_q.put({"type": "turn_frames", "turn": turn,
                              "images": images, "stats": stats})
        return [jpeg for _, jpeg in frames]

    # ------------------------------------------------------ rendering ----

    async def sender_loop(self):
        while True:
            msg = await self.out_q.get()
            try:
                if isinstance(msg, bytes):
                    await self.ws.send_bytes(msg)      # speech audio
                else:
                    await self.ws.send_text(json.dumps(msg))
            except Exception:
                return  # the page has gone; receive_loop will notice and clean up

    # -------------------------------------------------------- metrics ----

    async def summary_loop(self):
        while True:
            start = time.monotonic()
            await asyncio.sleep(SUMMARY_EVERY_S)
            elapsed = time.monotonic() - start

            frames, frame_bytes = self.frames.take_stats()
            if self.frames.latest is not None:
                await asyncio.to_thread(LATEST_FRAME.write_bytes, self.frames.latest)

            delays = np.array(self.audio_delays_ms) if self.audio_delays_ms else None
            log_event(
                "transport_summary",
                audio_msgs_per_s=round(self.audio_msgs / elapsed, 1),
                audio_delay_ms_p50=round(float(np.percentile(delays, 50)), 1) if delays is not None else None,
                audio_delay_ms_p95=round(float(np.percentile(delays, 95)), 1) if delays is not None else None,
                audio_backlog_max=self.max_audio_backlog,
                video_fps=round(frames / elapsed, 1),
                video_avg_kb=round(frame_bytes / frames / 1024, 1) if frames else None,
                audio_gap_ms_max=round(self.max_audio_gap_ms, 1),
                rtt_ms=self.client_stats.get("rtt_ms"),
                video_dropped_by_client=self.client_stats.get("dropped_frames"),
                page_visible=self.client_stats.get("visible"),
            )
            counts = self.keyframes.take_counts()
            log_event(
                "vision_summary",
                analysed=counts["analysed"],
                stale_skipped=max(frames - counts["analysed"], 0),
                blurry=counts["blurry"],
                new_keyframes=counts["keyframes"],
                keyframes_in_buffer=len(self.keyframes.keyframes),
                analyse_ms_avg=round(float(np.mean(self.analyse_ms)), 1) if self.analyse_ms else None,
            )
            self.audio_msgs = 0
            self.audio_delays_ms = []
            self.max_audio_backlog = 0
            self.max_audio_gap_ms = 0.0
            self.analyse_ms = []
