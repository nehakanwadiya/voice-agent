# Echo: a real-time voice and vision assistant

Echo listens to your microphone, watches your camera, and answers out loud about
what it sees and hears. It starts speaking **0.32 s** (typical) after you stop
talking, and goes quiet **within 0.15 s** when you talk over it. Everything runs
locally on one laptop GPU with free, open-source models. No cloud APIs are used.

| Requirement | Target | Result |
|---|---|---|
| Time to first audio byte (TTFAB), camera questions | under 500 ms | **319 ms p50, 386 ms p90** (32 runs) |
| Visual-verbal accuracy | answers match the picture | **100%** (32 of 32) |
| Barge-in: generation and playback cancelled | under 150 ms | **70 ms p50, 105 ms p90, 20 of 20 under 150 ms**, 0 leaked audio packets |
| Frame filtering | send only useful frames | **86 to 93% fewer image tokens** per turn |
| Voice activity detection | robust turn detection | **100% detected** down to 0 dB SNR white and pink noise, 0 false turns |

Measured on a Lenovo LOQ laptop: RTX 3050 6 GB, Ryzen 5 7235HS, 24 GB RAM, Windows 11.

## How it works

![How Echo works](docs/architecture.png)

```
 Browser                                   Server (FastAPI, one asyncio loop per connection)
 ─────────                                 ──────────────────────────────────────────────────
 mic ─ AudioWorklet (16 kHz, 32 ms) ──┐    ┌─> Silero VAD (CPU) ─> turn detector ──┐
                                      ├─WS─┤                                        │ events: speech_start,
 camera ─ 4 fps JPEG (backpressure) ──┘    └─> keyframe filter (blur + change) ─┐   │ user_quiet, speech_end
                                                                                │   v
 speaker <─ AudioWorklet player <─── WS ─── Piper TTS (CPU) <─ clause splitter <─ Qwen3-VL 2B (llama-server, GPU)
   (flush in 5 ms on barge-in)                                                   ^        ^
                                                                    faster-whisper base.en (GPU)
```

One WebSocket carries everything as binary messages (`[type][send time][payload]`):
audio in, JPEG frames in, and speech out. JSON messages carry events (transcripts,
timings, barge-in). A heartbeat measures round-trip time and the page reconnects
by itself if the connection drops.

### The latency budget

The trick to staying under 500 ms is to do as much as possible **before** the
user has finished, and to throw it away cheaply if they keep talking:

1. **While you talk**, the keyframes for the turn are picked and the vision
   model reads them into its cache (prefill). When you stop, only your words are left to read.
2. **The moment you go quiet** (first silent 32 ms window), speech-to-text starts on
   the audio so far, and the answer starts too: the model generates and the voice
   synthesizes, but nothing is sent yet.
3. **When the silence reaches 200 ms**, the turn is confirmed and the prepared
   audio is released at once. If you speak again inside those 200 ms, the
   speculative answer is dropped unheard and everything is restored.
4. Text streams from the model token by token. The first clause is cut short
   (at most 5 words) so the voice can start, and later clauses are longer for smoother speech.

| Stage (ms after you stop) | p50 | p90 |
|---|---|---|
| Transcript ready | 141 | 172 |
| First token from the vision model | 172 | 203 |
| First clause ready | 204 | 265 |
| End of turn confirmed | 234 | 249 |
| **First audio byte received by the client** | **319** | **386** |

### Barge-in

When the voice detector hears you while Echo is speaking (2 voiced windows,
about 64 ms), the server cancels the model request and the voice task, drops any
audio still queued, and sends the page an urgent `barge_in` message. The page's
audio thread empties its queue inside the next 5 ms block and reports when the
sound actually stopped.

### Frame filtering

Frames arrive at 4 fps. Each frame is scored for sharpness (blurry frames are
dropped) and compared with the last keyframe (a 32x32 thumbnail difference).
Only frames that show a real change become keyframes. For each question, up to 3
distinct, sharp keyframes from the turn are sent at 448 px, which saves 86 to 93%
of the image tokens compared with sending every frame.

### Conversation

The model keeps the last 8 exchanges, plus a short memory of facts you state
("my name is ..."). Short answers by default, full answers when you ask for a
recipe or steps. Camera pictures are attached only to questions about what the
camera sees (a word list: always attaching pictures, or letting the 2B model
decide, both measured worse). The model has no internet access, and it says so
instead of inventing news.

## Models (all free and local)

| Part | Model | Runs on |
|---|---|---|
| Voice activity | Silero VAD (ONNX) | CPU |
| Speech to text | faster-whisper `base.en` (float16) | GPU |
| Vision and language | Qwen3-VL 2B Instruct Q4_K_M, via Ollama's `llama-server` | GPU |
| Text to speech | Piper `en_US-lessac-medium` (ONNX) | CPU |

Switches (environment variables): `WHISPER_MODEL=small.en` (more robust in loud
noise, +0.12 s), `TTS_VOICE=kokoro` (Kokoro-82M on the GPU, more natural, +0.3 s),
`VLM_MODEL`, `BARGE_IN_FRAMES`.

## Hardware: what runs where

Echo checks the computer when it starts and picks the best mode by itself
(`FORCE_CPU=1` forces the CPU mode for testing).

| Computer | Speech to text | Vision model | First sound after you stop |
|---|---|---|---|
| NVIDIA GPU, 6 GB or more | Whisper base.en on the GPU | on the GPU | **about 0.3 to 0.4 s** (measured, RTX 3050 laptop) |
| Apple Silicon Mac (M1 or newer) | Whisper on the CPU | on the GPU (Metal) | not measured; expected around 1 s |
| Any other laptop or PC, CPU only | Whisper tiny.en on the CPU | on the CPU, smaller pictures | **about 5 s** (measured on a Ryzen 5 with the GPU switched off, locally and in Docker) |

Answers are the same in every mode (100% on the picture tests in GPU and CPU mode);
only the speed changes. At least 8 GB of RAM and about 4 GB of free disk are needed.

## Option A: Docker (any computer, easiest)

Needs only [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```
docker compose --profile cpu up --build      # any laptop or PC
docker compose --profile gpu up --build      # NVIDIA GPU (needs the NVIDIA container toolkit)
```

Then open http://localhost:8000. The first start downloads about 2 GB of models
(kept in a Docker volume for the next start).

## Option B: Windows, one command

Needs Python 3.11, [Ollama](https://ollama.com/download), and an NVIDIA GPU driver if you have an NVIDIA GPU.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

This creates `.venv`, installs the packages (CUDA libraries included, no CUDA
toolkit needed), downloads Silero VAD and the Piper voice, and pulls the Qwen3-VL
model with Ollama. Whisper downloads on the first start.

## Share a live link (free, no account)

After Option B, one command gives the Echo running on your laptop a public https link:

```powershell
powershell -ExecutionPolicy Bypass -File live.ps1
```

It starts Echo, opens a free [Cloudflare quick tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
and prints a link like `https://some-words.trycloudflare.com`. Visitors use their own
microphone and camera; the models run on your laptop. Measured through the link:
**402 ms** typical, 492 ms for the slowest tenth, 100% correct. The link works only while
the window stays open, changes every time, and anyone who has it can use Echo.

## Option C: macOS or Linux

Needs Python 3.11 and [Ollama](https://ollama.com/download) (for the model files).
On a Mac the script also installs `llama-server` with Homebrew; on Linux, install
it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
or set `LLAMA_SERVER` to its path.

```
bash setup.sh
.venv/bin/python -m uvicorn server:app
```

## Run

```powershell
.venv\Scripts\python.exe -m uvicorn server:app
```

Open http://localhost:8000, click **Start talking**, allow the microphone and
camera, then ask something like "What am I holding?". Use laptop speakers or
wired headphones: Bluetooth adds about 0.3 s of output delay.

The page shows the live transcript, the conversation, the timings of the last
answer, and (under "Under the hood") the frames picked for each turn.

## Reproduce the numbers

Start the server, then in a second terminal:

```powershell
# test clips are made with the Windows voices (needed once)
powershell -ExecutionPolicy Bypass -File bench\make_questions.ps1
powershell -ExecutionPolicy Bypass -File bench\make_bargein_clips.ps1
powershell -ExecutionPolicy Bypass -File bench\make_vad_clips.ps1

.venv\Scripts\python.exe bench\ttfab_benchmark.py --repeats 4 --label mine    # TTFAB + accuracy
.venv\Scripts\python.exe bench\bargein_benchmark.py --runs 20 --label mine    # barge-in
.venv\Scripts\python.exe bench\vad_benchmark.py                               # VAD in noise (no server needed)
.venv\Scripts\python.exe bench\frames_benchmark.py                            # frame filter (no server needed)
.venv\Scripts\python.exe bench\latency_report.py --last 20                    # your own live session
```

Each benchmark writes a Markdown and a JSON report to `bench/results/`. The
final numbers above are `ttfab_phase4_base.md`, `bargein_phase4_final.md`,
`vad_results.md` and `frames_*.md`. The other files there record earlier steps
of the speed work.

Every stage is also logged live to `logs/events.jsonl` (with rotation), so
any session can be profiled after the fact with `latency_report.py`.

## Project layout

```
server.py              FastAPI app: loads the models, one Session per WebSocket
agent/session.py       the per-connection pipeline: audio loop, VAD events, turns, barge-in
agent/vad.py           Silero VAD and the turn detector
agent/stt.py           faster-whisper with separate lanes for live and final transcripts
agent/keyframes.py     blur and change filter, frame selection per turn
agent/llm.py           runs llama-server (own port, restarted if it stops), streaming and prefill
agent/responder.py     conversation, clause splitting, speculative answers, speech output
agent/tts.py           Piper (default) and Kokoro voices
agent/events.py        structured event log
agent/config.py        every setting in one place
static/                the page and its two audio worklets
bench/                 benchmarks and their results
```

## Limits

- The 0.5 s target is met only with an NVIDIA GPU. CPU-only computers work,
  with about 5 s before Echo starts answering. Mac and Linux setup were written
  but only Windows was tested directly.
- Camera use is decided by a word list. A small sentence-embedding classifier
  would be the next step.
- English only.

---

Built with the assistance of [Claude Code](https://claude.com/claude-code).
