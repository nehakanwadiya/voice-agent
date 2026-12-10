"""One browser connection, split into independent tasks joined by queues.

    receive_loop  (ingestion)  WebSocket -> audio queue / frame slot / control
    vad_loop      (inference)  audio queue -> turn events -> transcriber jobs
    Transcriber   (inference)  jobs -> text
    sender_loop   (rendering)  out queue -> WebSocket -> page
    summary_loop  (metrics)    transport statistics every few seconds

No task waits on another directly: a slow transcription never stops audio
from being received or the voice detector from running.
"""
import asyncio
import json
import struct
import time
from collections import deque

import numpy as np
from fastapi import WebSocket

from .config import (FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, HEADER_BYTES,
                     IDLE_TIMEOUT_S, LOG_DIR, PARTIAL_EVERY_SAMPLES,
                     PREROLL_FRAMES, SUMMARY_EVERY_S, TYPE_AUDIO, TYPE_VIDEO)
from .events import log_event
from .frames import FrameStore
from .stt import Transcriber
from .vad import SileroVAD, TurnDetector

LATEST_FRAME = LOG_DIR / "latest.jpg"


class Session:
    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.audio_q = asyncio.Queue()     # (pcm bytes, arrival time)
        self.out_q = asyncio.Queue()       # dicts to send to the page
        self.frames = FrameStore()
        self.transcriber = Transcriber(self.out_q)

        # Transport statistics for the current summary window.
        self.audio_msgs = 0
        self.audio_delays_ms = []          # browser send -> server receive
        self.max_audio_backlog = 0         # most audio messages waiting for VAD
        self.client_stats = {}             # what the page reports in pings

    # ------------------------------------------------------------ run ----

    async def run(self):
        log_event("connected")
        tasks = [
            asyncio.create_task(self.vad_loop()),
            asyncio.create_task(self.transcriber.run()),
            asyncio.create_task(self.sender_loop()),
            asyncio.create_task(self.summary_loop()),
        ]
        try:
            await self.receive_loop()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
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
                self.audio_q.put_nowait((payload, now))
            elif kind == TYPE_VIDEO:
                self.frames.put(payload)

    async def handle_control(self, msg: dict):
        kind = msg.get("type")
        if kind == "ping":
            # Echo the page's timestamp so it can measure the round trip.
            self.client_stats = msg.get("stats", {})
            await self.out_q.put({"type": "pong", "t": msg.get("t")})
        elif kind == "hello":
            log_event("client_hello", reconnects=msg.get("reconnects", 0),
                      reconnect_ms=msg.get("reconnect_ms"))

    # ------------------------------------------------------ inference ----

    async def vad_loop(self):
        vad = SileroVAD()
        detector = TurnDetector()
        buffer = bytearray()
        preroll = deque(maxlen=PREROLL_FRAMES)  # audio from just before speech
        turn_audio = []                         # every frame of the current turn
        turn = 0
        new_samples = 0
        last_voice_t = 0.0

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
                    last_voice_t = now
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
                        self.transcriber.request_final(
                            turn, np.concatenate(turn_audio), last_voice_t)

                else:  # silence between turns
                    preroll.append(frame)

    # ------------------------------------------------------ rendering ----

    async def sender_loop(self):
        while True:
            msg = await self.out_q.get()
            try:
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
                rtt_ms=self.client_stats.get("rtt_ms"),
                video_dropped_by_client=self.client_stats.get("dropped_frames"),
            )
            self.audio_msgs = 0
            self.audio_delays_ms = []
            self.max_audio_backlog = 0
