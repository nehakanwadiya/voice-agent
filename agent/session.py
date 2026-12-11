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
import math
import os
import shutil
import struct
import time
from collections import deque

import numpy as np
from fastapi import WebSocket

from .config import (BARGE_IN_FRAMES, FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, HEADER_BYTES,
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
RECORDINGS_DIR = LOG_DIR / "recordings"
PREPARE_AFTER_S = 0.15  # pictures are picked and prefilled this long into a turn
PREPARE_GAP_S = 1.0     # and again at most this often (moving the camera makes many keyframes)
# Pictures of the user are only saved when asked for, and old ones are pruned:
#   RECORD_FRAMES=1      every analysed frame, for bench/frames_benchmark.py --recording
#   SAVE_DEBUG_FRAMES=1  logs/latest.jpg and the frames sent with each question (logs/turns)
RECORD_FRAMES = os.environ.get("RECORD_FRAMES") == "1"
SAVE_DEBUG_FRAMES = os.environ.get("SAVE_DEBUG_FRAMES") == "1"
KEEP_RECORDINGS = 3
KEEP_TURN_FRAMES = 100


def prune_saved_frames():
    """Keep the newest few recordings (plus any a benchmark result names) and turn frames."""
    results = LOG_DIR.parent / "bench" / "results"
    used = {p.stem.removeprefix("frames_recorded_") for p in results.glob("frames_recorded_*.md")}
    if RECORDINGS_DIR.exists():
        sessions = sorted(d for d in RECORDINGS_DIR.iterdir() if d.is_dir())
        for old in sessions[:-KEEP_RECORDINGS]:
            if old.name not in used:
                shutil.rmtree(old, ignore_errors=True)
    if TURN_FRAMES_DIR.exists():
        frames = sorted(TURN_FRAMES_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        for old in frames[:-KEEP_TURN_FRAMES]:
            old.unlink(missing_ok=True)


class Session:
    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.audio_q = asyncio.Queue()     # (pcm bytes, browser capture time in ms)
        self.out_q = asyncio.Queue()       # dicts to send to the page
        self.urgent = deque()              # messages that jump ahead of queued audio (barge-in)
        self.frames = FrameStore()
        self.transcriber = Transcriber(self.out_q)
        self.keyframes = KeyframeBuffer()
        self.responder = Responder(self.out_q)
        self.frame_ready = asyncio.Event()  # set when a new frame is in the slot
        self.turn_tasks = set()             # running frame selections
        self.session_id = time.strftime("%Y%m%d-%H%M%S")
        self.record_dir = RECORDINGS_DIR / self.session_id if RECORD_FRAMES else None

        # Statistics for the current summary window.
        self.audio_msgs = 0
        self.audio_delays_ms = []          # browser send -> server receive
        self.max_audio_backlog = 0         # most audio messages waiting for VAD
        self.scene_changes = 0             # keyframes so far: the scene changed this often
        self.prepared = None               # (turn, scene_changes, task): pictures picked and prefilled
        self.prepared_t = 0.0              # when the last preparation started
        self.prefill_task = None           # the vision model reading them
        self.mic_peak = 0.0                # loudest sample since the last summary (0..1)
        self.max_speech_prob = 0.0         # highest voice probability since the last summary
        self.last_audio_client_ms = None
        self.max_audio_gap_ms = 0.0        # longest pause between audio messages
        self.client_stats = {}             # what the page reports in pings
        self.analyse_ms = []               # time to analyse one frame

    # ------------------------------------------------------------ run ----

    async def run(self):
        log_event("connected", record_frames=RECORD_FRAMES, save_debug_frames=SAVE_DEBUG_FRAMES)
        await asyncio.to_thread(prune_saved_frames)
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
                self.audio_q.put_nowait((payload, client_ms))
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
        elif kind == "barge_in_done":
            # The page silenced the answer. All times on the browser's clock,
            # counted from the audio window in which the voice detector fired.
            onset = msg["onset_ms"]
            log_event("barge_in_stopped", turn=msg.get("turn"), was_playing=msg.get("was_playing"),
                      stop_received_ms=round(msg["received_ms"] - onset),
                      sound_stopped_ms=round(msg["stopped_ms"] - onset),
                      heard_stopped_ms=round(msg["heard_stop_ms"] - onset))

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
        voiced_run = 0                          # voiced windows since speech_start
        onset_client_ms = 0.0                   # browser time of the window where speech started
        early = None                            # (turn, last voice frame, future): early transcription

        while True:
            payload, client_ms = await self.audio_q.get()
            self.max_audio_backlog = max(self.max_audio_backlog, self.audio_q.qsize())
            buffer.extend(payload)

            while len(buffer) >= FRAME_BYTES:
                chunk = bytes(buffer[:FRAME_BYTES])
                del buffer[:FRAME_BYTES]
                frame = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                prob = vad(frame)
                self.mic_peak = max(self.mic_peak, float(np.abs(frame).max()))
                self.max_speech_prob = max(self.max_speech_prob, prob)
                event = detector.update(prob)
                now = time.monotonic()

                if event and event["type"] == "speech_start":
                    turn += 1
                    last_voice_t = speech_start_t = now
                    turn_audio = list(preroll) + [frame]
                    new_samples = 0
                    voiced_run = 1
                    onset_client_ms = client_ms
                    log_event("speech_start", turn=turn)
                    await self.out_q.put({"type": "speech_start", "turn": turn})
                    if voiced_run == BARGE_IN_FRAMES:
                        self.barge_in(turn, onset_client_ms)

                elif detector.speaking:
                    # Inside a turn: keep the audio, update live text now and then.
                    turn_audio.append(frame)
                    new_samples += FRAME_SAMPLES
                    if detector.last_voice_frame == detector.frame:
                        last_voice_t = now
                        last_voice_wall = time.time()
                        if early:   # the user talked on: drop the early job and answer
                            early[2].cancel()
                            early[3].cancel()
                            self.responder.abort(early[0])
                            early = None
                        # Pick the pictures and let the vision model read them while
                        # the user is still talking, so the GPU is free when they stop.
                        # Again only if the scene changed (a new keyframe) since.
                        if now - speech_start_t >= PREPARE_AFTER_S and (
                                self.prepared is None or self.prepared[:2] != (turn, self.scene_changes)) \
                                and now - self.prepared_t >= PREPARE_GAP_S \
                                and not (self.prefill_task and not self.prefill_task.done()):
                            # One preparation at a time, at most once a second: back-to-back
                            # prefills kept the GPU busy and made speech-to-text take seconds.
                            self.prepared_t = now
                            self.prepared = (turn, self.scene_changes, asyncio.create_task(
                                self.prepare_frames(turn, speech_start_t, now)))
                        voiced_run += 1
                        if voiced_run == BARGE_IN_FRAMES:
                            self.barge_in(turn, onset_client_ms)
                    elif detector.silent == 1 and \
                            detector.last_voice_frame - detector.start_frame + 1 >= detector.min_frames:
                        # The user just went quiet. Most such pauses end the turn,
                        # so start the final transcription now instead of waiting
                        # out the 200 ms end-of-turn silence. If they talk on, the
                        # early result is simply not used.
                        speech_samples = (len(turn_audio) - 1) * FRAME_SAMPLES
                        future = self.transcriber.covering_partial(turn, speech_samples) or \
                            self.transcriber.request_final(turn, np.concatenate(turn_audio),
                                                           last_voice_t, early=True)
                        # The pictures: those prepared during speech if the scene has
                        # not changed since, otherwise pick them now. No prefill once
                        # the user is quiet: it would slow down the transcription,
                        # which needs the GPU right now.
                        if self.prepared and self.prepared[:2] == (turn, self.scene_changes):
                            frames_task = self.prepared[2]
                        else:
                            frames_task = asyncio.create_task(self.select_frames(turn, speech_start_t, now))
                        # Start answering now too, during the end-of-turn pause:
                        # the answer is prepared but held back until the turn is
                        # confirmed (gate), and dropped if the user talks on.
                        gate = asyncio.Event()
                        spec = asyncio.create_task(self.handle_turn(
                            turn, np.concatenate(turn_audio), speech_start_t, last_voice_t,
                            last_voice_wall, future, frames_task, gate))
                        early = (turn, detector.last_voice_frame, future, spec, gate)
                        new_samples = 0
                    # Live text only while voice is present: a live job started
                    # in a pause would make the early final transcription wait.
                    if new_samples >= PARTIAL_EVERY_SAMPLES and detector.silent == 0 and \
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
                        # Confirm the answer started in the pause, if nothing was
                        # said after it; otherwise answer from scratch.
                        if early and early[:2] == (turn, event["last_voice_frame"]):
                            early[4].set()
                            task = early[3]
                        else:
                            if early:
                                early[3].cancel()
                                self.responder.abort(early[0])
                            task = asyncio.create_task(self.handle_turn(
                                turn, np.concatenate(turn_audio), speech_start_t,
                                last_voice_t, last_voice_wall))
                        early = None
                        self.turn_tasks.add(task)
                        task.add_done_callback(self.turn_tasks.discard)
                    elif early:   # too short after all: drop the early work
                        early[2].cancel()
                        early[3].cancel()
                        self.responder.abort(early[0])
                        early = None

                else:  # silence between turns
                    preroll.append(frame)

    def barge_in(self, turn: int, onset_client_ms: float):
        """The user started talking while Echo answers: stop her at once.

        Cancels the model and the voice, and sends the page an urgent "stop"
        that overtakes any speech audio still waiting in the send queue.
        """
        if not self.responder.is_speaking():
            return
        answer_turn = self.responder.interrupt()
        self.urgent.append({"type": "barge_in", "turn": turn, "answer_turn": answer_turn,
                            "onset_ms": onset_client_ms})
        self.out_q.put_nowait(None)   # wake the sender if it is waiting
        log_event("barge_in", turn=turn, answer_turn=answer_turn,
                  detected_after_onset_ms=round(time.time() * 1000 - onset_client_ms))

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
            if result == "keyframe":
                self.scene_changes += 1
            self.analyse_ms.append((time.perf_counter() - started) * 1000)
            if self.record_dir is not None:
                await asyncio.to_thread(self._record, jpeg, t, result)

    def _record(self, jpeg: bytes, t: float, result: str):
        self.record_dir.mkdir(parents=True, exist_ok=True)
        name = f"{t:.3f}.jpg"
        (self.record_dir / name).write_bytes(jpeg)
        with (self.record_dir / "index.jsonl").open("a") as f:
            f.write(json.dumps({"t": t, "file": name, "live_result": result}) + "\n")

    async def prepare_frames(self, turn: int, start_t: float, end_t: float) -> list:
        """Pick the turn's pictures while the user is talking, and prefill them."""
        images = await self.select_frames(turn, start_t, end_t)
        self.prefill_task = asyncio.create_task(self.responder.prefill(turn, images))
        return images

    async def handle_turn(self, turn, audio, start_t, t0, t0_wall, text_future=None,
                          frames_task=None, gate=None):
        """The user finished a turn: transcribe it, pick frames, then answer.

        Transcription (GPU) and frame selection (CPU) run at the same time.
        t0 is when the user really stopped speaking; every stage is timed from it.
        text_future is the early transcription started when the user went quiet.
        """
        early = text_future is not None
        if not early:
            text_future = self.transcriber.request_final(turn, audio, t0)
        if frames_task is None:   # no pictures picked during the pause
            frames_task = asyncio.create_task(self.select_frames(turn, start_t, t0))
        marks = {"end_of_turn_ms": round((time.monotonic() - t0) * 1000), "early_transcript": early}
        text = await text_future
        marks["stt_final_ms"] = round((time.monotonic() - t0) * 1000)
        images = await frames_task
        marks["frames_ready_ms"] = round((time.monotonic() - t0) * 1000)
        if gate is not None:
            # Speculative: start the answer now (held back inside the
            # responder), show the rest once the turn is confirmed.
            skipped = None
            if text and llm.available:
                skipped = self.responder.start(turn, text, images, t0, t0_wall, marks, gate)
            await gate.wait()
            await self.transcriber.publish_final(turn, text, len(audio), t0)
            if not text:
                log_event("turn_skipped", turn=turn, reason="empty transcript")
            elif not llm.available:
                log_event("turn_skipped", turn=turn, reason="vision model not available")
            elif skipped:
                log_event("turn_skipped", turn=turn, reason=skipped, text=text)
                await self.out_q.put({"type": "turn_skipped", "turn": turn, "reason": skipped})
            return
        if early:   # the early job was kept quiet in case the user talked on
            await self.transcriber.publish_final(turn, text, len(audio), t0)
        if not text:
            log_event("turn_skipped", turn=turn, reason="empty transcript")
            return
        if not llm.available:
            log_event("turn_skipped", turn=turn, reason="vision model not available")
            return
        skipped = self.responder.start(turn, text, images, t0, t0_wall, marks)
        if skipped:
            log_event("turn_skipped", turn=turn, reason=skipped, text=text)
            await self.out_q.put({"type": "turn_skipped", "turn": turn, "reason": skipped})

    async def select_frames(self, turn: int, start_t: float, end_t: float) -> list:
        """At the end of a turn, pick the frames the vision model will see."""
        started = time.perf_counter()
        frames, stats = await asyncio.to_thread(self.keyframes.select, start_t, end_t)
        if not frames:
            return []
        select_ms = round((time.perf_counter() - started) * 1000, 1)
        log_event("frames_selected", turn=turn, select_ms=select_ms, **stats)

        images = []
        for i, (_, jpeg) in enumerate(frames):
            if SAVE_DEBUG_FRAMES:
                TURN_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
                path = TURN_FRAMES_DIR / f"{self.session_id}_turn{turn}_{i + 1}.jpg"
                await asyncio.to_thread(path.write_bytes, jpeg)
            images.append("data:image/jpeg;base64," + base64.b64encode(jpeg).decode())
        await self.out_q.put({"type": "turn_frames", "turn": turn,
                              "images": images, "stats": stats})
        return [jpeg for _, jpeg in frames]

    # ------------------------------------------------------ rendering ----

    async def sender_loop(self):
        cancelled = self.responder.cancelled_turns
        while True:
            msg = await self.out_q.get()
            try:
                while self.urgent:                     # barge-in "stop" goes first
                    await self.ws.send_text(json.dumps(self.urgent.popleft()))
                if msg is None:                        # only a wake-up
                    continue
                if isinstance(msg, bytes) and struct.unpack_from("<I", msg, HEADER_BYTES)[0] in cancelled:
                    continue                           # speech of an interrupted answer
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
            if SAVE_DEBUG_FRAMES and self.frames.latest is not None:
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
                # Microphone check: a silent or muted mic shows about -90 dBFS and
                # voice probability near 0; normal speech peaks around -20 to -6 dBFS.
                mic_peak_dbfs=round(20 * math.log10(max(self.mic_peak, 1e-5)), 1),
                max_voice_prob=round(self.max_speech_prob, 2),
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
            self.mic_peak = self.max_speech_prob = 0.0
            self.max_audio_gap_ms = 0.0
            self.analyse_ms = []
