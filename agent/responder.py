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
from .config import (CLAUSE_MIN_WORDS, FIRST_CLAUSE_MAX_WORDS, FIRST_CLAUSE_MIN_WORDS, HISTORY_TURNS,
                     MAX_SENTENCES, SYSTEM_PROMPT, SYSTEM_PROMPT_CHAT, TTS_CHUNK_MS, TTS_SAMPLE_RATE,
                     TYPE_TTS_AUDIO, VISUAL_WORDS, VLM_MODEL)
from .events import log_event

VISUAL_QUESTION = re.compile(r"\b(" + "|".join(VISUAL_WORDS) + r")\b", re.IGNORECASE)
CARRY_SECONDS = 5.0
MAX_WORDS = 170               # spoken reply cap, also for replies without full stops
STOP_WORDS = {"stop", "wait", "quiet", "shush", "enough", "pause", "nevermind"}
STOP_PHRASE = re.compile(r"\b(never mind|hold on|be quiet|shut up|that's enough|one sec)\b")
FILLER_WORDS = {"oh", "okay", "ok", "hmm", "hm", "uh", "um", "ah", "mm", "mhm", "huh",
                "cool", "alright", "all", "right", "so", "well", "it's", "its", "i", "yeah",
                "nice", "great", "and", "but", "the", "a", "is", "it", "that's", "wow"}
FOLLOW_UP = re.compile(r"\?|\b(now|and|that|again|else|other)\b", re.IGNORECASE)
SELF_INTRO = re.compile(r"^(I'?m|I am) Echo\b", re.IGNORECASE)
ASKS_IDENTITY = re.compile(r"\b(your name|who are you|yourself|what are you)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"[.!?]\s*$")
CLAUSE_END = re.compile(r"[,;:.!?]\s*$")
CHUNK_SAMPLES = TTS_SAMPLE_RATE * TTS_CHUNK_MS // 1000
FORCE_CLAUSE_WORDS = 25       # a list with no punctuation still gets spoken in pieces
# A turn ending like this is unfinished ("I want to make noodles with"): the
# user paused mid-sentence, so wait for the rest instead of answering.
UNFINISHED = re.compile(r"\b(with|and|or|but|the|a|an|to|of|for|about|my|your|some|"
                        r"from|because|if|like)\W*$", re.IGNORECASE)
# Things the user says about themselves, remembered for the whole conversation.
FACT = re.compile(r"\b(my name is|i am|i'm|i want|i like|i love|i need|i have|i live|i work)\b",
                  re.IGNORECASE)
MAX_FACTS = 8
MARKDOWN = re.compile(r"[*#_`>|~]+")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def speakable(piece: str) -> str:
    """Remove what a voice cannot say: markdown symbols, emojis, list dashes."""
    piece = MARKDOWN.sub("", EMOJI.sub("", piece))
    piece = piece.replace("\n", " ").replace(" - ", ", ")
    return re.sub(r"\s*[—–]\s*", ", ", piece)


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
            # A long first clause would delay the first sound (the voice makes a
            # whole piece at once), so it is cut after FIRST_CLAUSE_MAX_WORDS.
            ready = SENTENCE_END.search(self.buffer) or words > FIRST_CLAUSE_MAX_WORDS or (
                words >= FIRST_CLAUSE_MIN_WORDS and CLAUSE_END.search(self.buffer))
        else:
            ready = SENTENCE_END.search(self.buffer) or (
                words >= CLAUSE_MIN_WORDS and CLAUSE_END.search(self.buffer))
        ready = ready or words >= FORCE_CLAUSE_WORDS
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
        # Barge-in bookkeeping.
        self.answer_turn = None    # turn of the answer being produced or played
        self.audio_end_wall = 0.0  # estimated time the page finishes playing it
        self.cancelled_turns = set()  # answers whose leftover audio must be dropped
        self.answer_text = ""      # the question being answered
        self.audio_started = False # has any of the answer been sent to the page?
        # Words the user said that got no answer yet (a fragment like "Oh, it's",
        # or a question interrupted before Echo spoke): joined to the next turn.
        self.carry, self.carry_t = "", 0.0
        self.facts = []            # the user's own statements, kept for the whole session
        # An answer started before the turn was confirmed: (turn, gate, saved state).
        self.speculative = None

    def is_speaking(self) -> bool:
        """Is an answer being prepared, or still playing on the page?"""
        busy = self.task is not None and not self.task.done()
        return busy or time.time() < self.audio_end_wall

    def interrupt(self):
        """The user started talking over the answer: stop it everywhere."""
        turn = self.answer_turn
        if not self.audio_started:
            # Echo had not said anything yet: the user was probably still
            # talking after a pause ("Okay, tell me ... about this").
            self.carry, self.carry_t = self.answer_text, time.monotonic()
        self.cancel()
        self.cancelled_turns.add(turn)
        self.audio_end_wall = 0.0
        return turn

    def start(self, turn, text, images, t0_mono, t0_wall, timings, gate=None):
        """Begin answering; a newer turn cancels an older answer.

        Returns None, or the reason the turn gets no answer at all.

        With a gate (an asyncio.Event), the answer is speculative: it is
        prepared at once but nothing reaches the page until the gate is set,
        when the turn is confirmed. If the user talks on, abort() drops it
        and puts everything back as it was.
        """
        if gate is not None:
            self.speculative = (turn, gate, (
                self.carry, self.carry_t, list(self.facts), self.last_visual, self.use_history,
                self.answer_turn, self.answer_text, self.audio_started, self.audio_end_wall))
        self.cancel()
        if self.carry and time.monotonic() - self.carry_t < CARRY_SECONDS:
            text = f"{self.carry} {text}"
        self.carry = ""
        said = re.sub(r"[^\w\s']", " ", text.lower()).split()
        if (len(said) <= 3 and STOP_WORDS & set(said)) or (
                len(said) <= 4 and STOP_PHRASE.search(" ".join(said))):
            return "stop command"           # "Stop", "Wait", "Echo, stop": just be quiet
        if all(w in FILLER_WORDS for w in said):
            # "Oh", "Okay", "Oh, it's": nothing to answer. Keep it in case the
            # user goes on ("Oh, it's ... a bottle?").
            self.carry, self.carry_t = text, time.monotonic()
            return "filler"
        if UNFINISHED.search(text) and not text.rstrip().endswith("?"):
            # "Yeah, go ahead with" ... "recipe.": wait for the rest of the sentence.
            self.carry, self.carry_t = text, time.monotonic()
            return "unfinished sentence"
        self.remember(text)
        words = len(said)
        # Short follow-ups to a visual question ("And now?") still need the picture.
        # ("Okay." or "Hmm." after one is not a follow-up.)
        visual = VISUAL_QUESTION.search(text) or (
            self.last_visual and words <= 8 and FOLLOW_UP.search(text))
        if not visual:
            # Small talk ("Oh.", "My name is Sam.") goes without pictures: with a
            # picture attached the 2B model describes it whatever was said.
            images = []
        self.last_visual = bool(visual)
        # A one- or two-word remark ("Oh.", "Come.") gets no history, otherwise
        # the small model just repeats its previous answer.
        self.use_history = words > 2 or "?" in text
        self.answer_turn = turn
        self.answer_text = text
        self.audio_started = False
        self.audio_end_wall = 0.0   # the page replaces an older answer's audio
        self.task = asyncio.create_task(
            self._respond(turn, text, images, t0_mono, t0_wall, timings, gate))
        return None

    def abort(self, turn: int):
        """The user talked on: drop the speculative answer for `turn`, unheard."""
        if not self.speculative or self.speculative[0] != turn or self.speculative[1].is_set():
            return
        _, _, saved = self.speculative
        self.speculative = None
        self.cancel()
        (self.carry, self.carry_t, self.facts, self.last_visual, self.use_history,
         self.answer_turn, self.answer_text, self.audio_started, self.audio_end_wall) = saved
        log_event("speculative_answer_dropped", turn=turn)

    def remember(self, text: str):
        """Keep what the user says about themselves ("I want to make noodles"),
        so it is not forgotten when older turns drop out of the history."""
        if FACT.search(text) and "?" not in text and len(text.split()) >= 3 and text not in self.facts:
            self.facts = (self.facts + [text])[-MAX_FACTS:]

    def system_prompt(self, with_images: bool) -> str:
        base = SYSTEM_PROMPT if with_images else SYSTEM_PROMPT_CHAT
        # The date only (not the time), so the prompt stays the same all day and
        # the model server can keep reusing its cached start.
        base += time.strftime(" Today is %A, %d %B %Y.")
        if not self.facts:
            return base
        # Quoted and marked as the user's own words: written plainly ("My name
        # is Sam"), the small model took them as facts about itself.
        said = " ".join(f'"{fact}"' for fact in self.facts)
        return base + f" The user said this about themselves (about the user, not you): {said}"

    def recent_history(self) -> list:
        """The earlier exchanges sent with a question, newest HISTORY_TURNS of them.

        Two kinds are left out, because the small model copies them over and
        over: exchanges started by a one- or two-word remark (often a misheard
        word, like "Thai" for "Hi"), and replies that repeat a newer reply
        word for word ("Want to make a Thai dish?" five times).
        """
        kept, seen = [], set()
        for user_text, reply in reversed(self.history):
            key = re.sub(r"\W+", " ", reply.lower()).strip()
            if key in seen or (len(user_text.split()) <= 2 and "?" not in user_text):
                continue
            seen.add(key)
            kept.append((user_text, reply))
            if len(kept) == HISTORY_TURNS:
                break
        return kept[::-1]

    async def prefill(self, turn: int, images: list):
        """Let the model read the camera pictures while the user may still be talking.

        Sent when the user goes quiet, before the turn is confirmed. The
        request has the same start as the real one (system prompt, history,
        pictures), so the model server keeps it in its cache and the real
        question only adds the words. If the user talks on, or asks
        something that needs no pictures, the work is simply not reused.
        """
        if not images or self.is_speaking():
            return   # never delay an answer that is being produced
        messages = llm.build_messages(self.system_prompt(True), self.recent_history(), ".", images)
        try:
            prefill_ms = await llm.prefill(self.client, messages)
            log_event("vlm_prefill", turn=turn, images=len(images), prefill_ms=prefill_ms)
        except httpx.HTTPError as err:
            log_event("vlm_prefill_failed", turn=turn, error=str(err))

    def cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()

    async def close(self):
        self.cancel()
        await self.client.aclose()

    async def _respond(self, turn, text, images, t0_mono, t0_wall, timings, gate=None):
        def ms_since_t0():
            return round((time.monotonic() - t0_mono) * 1000)

        marks = dict(timings)       # stage -> ms after t0
        clauses = asyncio.Queue()
        reply_parts = []
        spoken = []                 # the clauses actually spoken (the reply we keep)

        # Everything for the page goes through an outbox. A speculative answer
        # (gate given) fills it while the turn is not yet confirmed: the model
        # and the voice keep working, and the page gets it all, in order, the
        # moment the gate opens.
        outbox = asyncio.Queue()

        async def forward():
            if gate is not None and not gate.is_set():
                await gate.wait()
                marks["end_of_turn_ms"] = ms_since_t0()
            while (message := await outbox.get()) is not None:
                await self.out.put(message)
                if isinstance(message, bytes) and "first_audio_ms" not in marks:
                    # TTFAB: the first audio byte is handed to the sender.
                    marks["first_audio_ms"] = ms_since_t0()
                    log_event("first_audio", turn=turn, ttfab_ms=marks["first_audio_ms"])

        async def send(message):
            outbox.put_nowait(message)

        forwarder = asyncio.create_task(forward())
        await send({"type": "response_start", "turn": turn, "t0_ms": t0_wall * 1000})

        async def produce():
            splitter = ClauseSplitter()
            sentences = 0
            history = self.recent_history() if self.use_history else []
            messages = llm.build_messages(self.system_prompt(bool(images)), history, text, images)
            marks["vlm_request_ms"] = ms_since_t0()
            async for piece in llm.stream_reply(self.client, messages):
                if "vlm_first_token_ms" not in marks:
                    marks["vlm_first_token_ms"] = ms_since_t0()
                piece = speakable(piece)
                if not piece:
                    continue
                reply_parts.append(piece)
                await send({"type": "reply_text", "turn": turn, "text": piece})
                clause = splitter.feed(piece)
                if clause:
                    if SELF_INTRO.match(clause) and spoken and not ASKS_IDENTITY.search(text):
                        break   # the small model's habit "I'm Echo, your assistant": drop it
                    if "first_clause_ms" not in marks:
                        marks["first_clause_ms"] = ms_since_t0()
                    spoken.append(clause)
                    await clauses.put(clause)
                    if SENTENCE_END.search(clause):
                        sentences += 1
                    if sentences >= MAX_SENTENCES or sum(len(c.split()) for c in spoken) >= MAX_WORDS:
                        break   # stop the model: long replies sound slow and ramble
            last = splitter.flush()
            if last and sentences < MAX_SENTENCES and \
                    sum(len(c.split()) for c in spoken) < MAX_WORDS and not (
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
                # The page plays from its first piece at real speed, so this
                # estimates when it will finish (used to know if a barge-in
                # still has something to stop).
                start = max(time.time() + 0.1, self.audio_end_wall)
                self.audio_end_wall = start + len(pcm) / TTS_SAMPLE_RATE
                self.audio_started = True
                for i in range(0, len(pcm), CHUNK_SAMPLES):
                    await send(audio_packet(turn, pcm[i:i + CHUNK_SAMPLES].tobytes()))

        try:
            await asyncio.gather(produce(), speak())
            outbox.put_nowait(None)
            await forwarder          # everything handed to the page
        except asyncio.CancelledError:
            forwarder.cancel()
            log_event("response_cancelled", turn=turn, after_ms=ms_since_t0())
            heard = gate is None or gate.is_set()
            if spoken and heard:   # remember what was (at least partly) said before the interruption
                self.history.append((text, " ".join(spoken)))
            raise
        except httpx.HTTPError as err:
            forwarder.cancel()
            log_event("response_error", turn=turn, error=str(err))
            return

        reply = " ".join(spoken)
        self.history.append((text, reply))
        log_event("response_done", turn=turn, model=VLM_MODEL, images=len(images),
                  question=text, reply=reply, **marks)
        await self.out.put({"type": "response_done", "turn": turn, "reply": reply,
                            "timings": marks})
