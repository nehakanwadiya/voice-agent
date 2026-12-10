"""One spoken answer: stream the model's words, speak them clause by clause.

Three stages run at the same time, joined by a queue:
    stream_reply  -> words -> clause splitter -> clause queue
    tts worker    -> clause queue -> Kokoro -> 40 ms audio pieces -> page
so the first clause is already playing while the model is still writing the
rest. Every stage is timed from t0, the moment the user really stopped
speaking (the last voiced audio window).
"""
import asyncio
import re
import struct
import time

import httpx
import numpy as np

from . import llm, tts
from .config import (CLAUSE_MIN_WORDS, FIRST_CLAUSE_MIN_WORDS, HISTORY_TURNS,
                     MAX_SENTENCES, SYSTEM_PROMPT, SYSTEM_PROMPT_CHAT, TTS_CHUNK_MS, TTS_SAMPLE_RATE,
                     TYPE_TTS_AUDIO, VISUAL_WORDS, VLM_MODEL)
from .events import log_event

VISUAL_QUESTION = re.compile(r"\b(" + "|".join(VISUAL_WORDS) + r")\b", re.IGNORECASE)
FOLLOW_UP = re.compile(r"\?|\b(now|and|that|again|else|other)\b", re.IGNORECASE)
SELF_INTRO = re.compile(r"^(I'?m|I am) Nova\b", re.IGNORECASE)
ASKS_IDENTITY = re.compile(r"\b(your name|who are you|yourself|what are you)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"[.!?]\s*$")
CLAUSE_END = re.compile(r"[,;:.!?]\s*$")
CHUNK_SAMPLES = TTS_SAMPLE_RATE * TTS_CHUNK_MS // 1000


def audio_packet(turn: int, pcm: bytes) -> bytes:
    return bytes([TYPE_TTS_AUDIO]) + struct.pack("<dI", time.time() * 1000, turn) + pcm


class ClauseSplitter:
    """Cuts the streamed text into pieces that can be spoken on their own.

    The first piece is cut as early as possible (a comma after 4 words) so
    speech can start soon; later pieces are longer for smoother speech.
    """

    def __init__(self):
        self.buffer = ""
        self.first = True

    def feed(self, piece: str):
        self.buffer += piece
        words = len(self.buffer.split())
        if self.first:
            # A finished short sentence ("A red bottle.") goes at once.
            ready = SENTENCE_END.search(self.buffer) or (
                words >= FIRST_CLAUSE_MIN_WORDS and CLAUSE_END.search(self.buffer))
        else:
            ready = SENTENCE_END.search(self.buffer) or (
                words >= CLAUSE_MIN_WORDS and CLAUSE_END.search(self.buffer))
        if ready:
            clause, self.buffer, self.first = self.buffer.strip(), "", False
            return clause
        return None

    def flush(self):
        clause, self.buffer = self.buffer.strip(), ""
        return clause or None


class Responder:
    def __init__(self, out_q: asyncio.Queue):
        self.out = out_q
        self.client = httpx.AsyncClient()
        self.history = []          # [(user text, assistant text)]
        self.task = None           # the answer being produced now
        self.last_visual = False   # was the previous question about the camera?
        self.use_history = True

    def start(self, turn, text, images, t0_mono, t0_wall, timings):
        """Begin answering; a newer turn cancels an older answer."""
        self.cancel()
        words = len(text.split())
        # Short follow-ups to a visual question ("And now?") still need the picture.
        # ("Okay." or "Hmm." after one is not a follow-up.)
        visual = VISUAL_QUESTION.search(text) or (
            self.last_visual and words <= 4 and FOLLOW_UP.search(text))
        if not visual:
            # Small talk ("Oh.", "My name is Sam.") goes without pictures: with a
            # picture attached the 2B model describes it whatever was said.
            images = []
        self.last_visual = bool(visual)
        # A one- or two-word remark ("Oh.", "Come.") gets no history, otherwise
        # the small model just repeats its previous answer.
        self.use_history = words > 2 or "?" in text
        self.task = asyncio.create_task(
            self._respond(turn, text, images, t0_mono, t0_wall, timings))

    def cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()

    async def close(self):
        self.cancel()
        await self.client.aclose()

    async def _respond(self, turn, text, images, t0_mono, t0_wall, timings):
        def ms_since_t0():
            return round((time.monotonic() - t0_mono) * 1000)

        marks = dict(timings)       # stage -> ms after t0
        clauses = asyncio.Queue()
        reply_parts = []
        spoken = []                 # the clauses actually spoken (the reply we keep)
        await self.out.put({"type": "response_start", "turn": turn, "t0_ms": t0_wall * 1000})

        async def produce():
            splitter = ClauseSplitter()
            sentences = 0
            history = self.history[-HISTORY_TURNS:] if self.use_history else []
            system = SYSTEM_PROMPT if images else SYSTEM_PROMPT_CHAT
            messages = llm.build_messages(system, history, text, images)
            marks["vlm_request_ms"] = ms_since_t0()
            async for piece in llm.stream_reply(self.client, messages):
                if "vlm_first_token_ms" not in marks:
                    marks["vlm_first_token_ms"] = ms_since_t0()
                reply_parts.append(piece)
                await self.out.put({"type": "reply_text", "turn": turn, "text": piece})
                clause = splitter.feed(piece)
                if clause:
                    if SELF_INTRO.match(clause) and spoken and not ASKS_IDENTITY.search(text):
                        break   # the small model's habit "I'm Nova, your assistant": drop it
                    if "first_clause_ms" not in marks:
                        marks["first_clause_ms"] = ms_since_t0()
                    spoken.append(clause)
                    await clauses.put(clause)
                    if SENTENCE_END.search(clause):
                        sentences += 1
                        if sentences >= MAX_SENTENCES:
                            break   # stop the model: long replies sound slow and ramble
            last = splitter.flush()
            if last and sentences < MAX_SENTENCES and not (
                    SELF_INTRO.match(last) and spoken and not ASKS_IDENTITY.search(text)):
                marks.setdefault("first_clause_ms", ms_since_t0())
                spoken.append(last)
                await clauses.put(last)
            marks["vlm_done_ms"] = ms_since_t0()
            await clauses.put(None)

        async def speak():
            while (clause := await clauses.get()) is not None:
                started = time.monotonic()
                audio = await asyncio.to_thread(tts.synthesize, clause)
                if "tts_first_synth_ms" not in marks:
                    marks["tts_first_synth_ms"] = round((time.monotonic() - started) * 1000)
                pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
                for i in range(0, len(pcm), CHUNK_SAMPLES):
                    await self.out.put(audio_packet(turn, pcm[i:i + CHUNK_SAMPLES].tobytes()))
                    if "first_audio_ms" not in marks:
                        # TTFAB: the first audio byte is handed to the sender.
                        marks["first_audio_ms"] = ms_since_t0()
                        log_event("first_audio", turn=turn, ttfab_ms=marks["first_audio_ms"])

        try:
            await asyncio.gather(produce(), speak())
        except asyncio.CancelledError:
            log_event("response_cancelled", turn=turn, after_ms=ms_since_t0())
            raise
        except httpx.HTTPError as err:
            log_event("response_error", turn=turn, error=str(err))
            return

        reply = " ".join(spoken)
        self.history.append((text, reply))
        log_event("response_done", turn=turn, model=VLM_MODEL, images=len(images),
                  question=text, reply=reply, **marks)
        await self.out.put({"type": "response_done", "turn": turn, "reply": reply,
                            "timings": marks})
