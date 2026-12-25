# Echo: a real-time voice and vision assistant

**Talk to it, show it things, interrupt it. Echo answers out loud in about a third of a second, running entirely on one laptop with free, open-source models.**

![Echo answering a question about the camera picture](docs/screenshot.png)
<sub>A real run: the camera shows a test picture, a recorded voice asks the question, and Echo's answer and timings are live from that run (407 ms to first sound). Burgundy is you, olive green is Echo.</sub>

---

**Contents:** [Results](#results) · [What makes it different](#what-makes-it-different) · [How it works](#how-it-works) · [Built with](#built-with) · [Run it](#run-it) · [Reproduce the numbers](#reproduce-the-numbers) · [Project layout](#project-layout) · [Limits](#limits)

## Results

Every number below was measured with the benchmark scripts in [`bench/`](bench/), and the reports are saved in [`bench/results/`](bench/results/).

| What | Target | Measured |
|---|---|---|
| **Time to first audio** after you stop talking, camera questions | under 500 ms | **319 ms typical, 386 ms for the slowest tenth** (32 runs) |
| **Answers match the picture** | correct | **100%** (32 of 32) |
| **Barge-in:** Echo stops when you talk over it | under 150 ms | **70 ms typical, 105 ms slowest tenth**, 20 of 20 under 150 ms, no audio leaked after the stop |
| **Frame filtering:** only useful camera frames reach the model | send fewer | **86 to 93% fewer image tokens** per turn |
| **Voice detection in noise** | robust | **100% of speech detected** down to 0 dB white and pink noise, 0 false turns |
| **Through a public link** (Cloudflare tunnel) | | **402 ms typical**, 100% correct |

Hardware: Lenovo LOQ laptop, RTX 3050 6 GB, Ryzen 5 7235HS, 24 GB RAM, Windows 11. Reports: [`ttfab_phase4_base`](bench/results/ttfab_phase4_base.md), [`bargein_phase4_final`](bench/results/bargein_phase4_final.md), [`vad_results`](bench/results/vad_results.md), [`frames_recorded`](bench/results/frames_recorded_20261210-221658.md), [`ttfab_live_link`](bench/results/ttfab_live_link.md).

## What makes it different

Most voice assistants wait for you to finish, then run speech-to-text, then the language model, then the voice, one after another. Each step adds delay, and the camera usually sends every frame. Echo is built around getting a head start without ever playing a wrong answer.

| A typical voice pipeline | Echo |
|---|---|
| Waits for a long silence (often 0.5 to 1 s) before doing anything | Starts preparing the answer at the **first quiet moment**, and only releases it after 200 ms of silence. If you keep talking, the draft is thrown away unheard. |
| Reads the camera pictures after you ask | **Reads the pictures while you are still talking**, so when you stop only your words are left to process |
| Sends every camera frame, or just the latest one | **Keeps only sharp frames that show a real change**, up to 3 per question: 86 to 93% fewer image tokens |
| Speaks once a whole sentence is ready | Streams words as they come and **speaks the first short phrase** (5 words at most) right away |
| Interrupting it is slow or not possible | **Stops in about 70 ms** when you talk over it: cancels the model, the voice and the queued audio |
| Calls paid cloud APIs | **Runs fully on the laptop**: no API keys, no cost per question, nothing leaves the computer |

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

One WebSocket carries everything as binary messages (`[type][send time][payload]`): microphone audio and camera frames in, Echo's voice out. Small JSON messages carry events such as transcripts, timings and barge-in. A heartbeat measures the round trip, and the page reconnects by itself if the connection drops.

<details>
<summary><b>The latency budget: where the 319 ms goes</b></summary>

1. **While you talk**, the keyframes for the turn are picked and the vision model reads them into its cache (prefill).
2. **The moment you go quiet** (the first silent 32 ms window), speech-to-text runs on the audio so far, and the answer starts: the model generates and the voice synthesizes, but nothing is sent yet.
3. **When the silence reaches 200 ms**, the turn is confirmed and the prepared audio is released at once. If you speak again inside those 200 ms, the draft answer is dropped unheard.
4. Text streams from the model token by token. The first phrase is kept short so the voice can start, and later phrases are longer so the speech sounds smooth.

| Stage (ms after you stop) | Typical | Slowest tenth |
|---|---|---|
| Transcript ready | 141 | 172 |
| First word from the vision model | 172 | 203 |
| First phrase ready | 204 | 265 |
| End of turn confirmed | 234 | 249 |
| **First audio received by the browser** | **319** | **386** |

</details>

<details>
<summary><b>Barge-in: how Echo stops when you interrupt</b></summary>

When the voice detector hears you while Echo is speaking (2 voiced windows, about 64 ms), the server cancels the model request and the voice task, drops any audio still queued, and sends the page an urgent `barge_in` message. The page's audio thread empties its queue within the next 5 ms block and reports when the sound actually stopped.

</details>

<details>
<summary><b>Frame filtering: which camera pictures the model sees</b></summary>

Frames arrive at 4 per second. Each one is scored for sharpness (blurry frames are dropped) and compared with the last keyframe using a 32x32 thumbnail. Only frames that show a real change become keyframes. For each question, up to 3 distinct, sharp keyframes from that turn are sent at 448 px.

</details>

<details>
<summary><b>Conversation and memory</b></summary>

Echo keeps the last 8 exchanges, plus a short memory of facts you tell it ("my name is ..."). Answers are short by default, and longer when you ask for steps or a recipe. Camera pictures are attached only to questions about what the camera sees. Always attaching them, or letting the 2B model decide, both measured worse. The model has no internet access and says so instead of making up news.

</details>

## Built with

All free and open source, all running locally.

| Part | Model or tool | Runs on |
|---|---|---|
| Voice activity detection | Silero VAD (ONNX) | CPU |
| Speech to text | faster-whisper `base.en` (float16) | GPU |
| Vision and language | Qwen3-VL 2B Instruct (Q4_K_M) through `llama-server` | GPU |
| Text to speech | Piper `en_US-lessac-medium` (ONNX) | CPU |
| Server | Python, FastAPI, WebSockets, asyncio | |
| Page | Plain HTML and JavaScript, AudioWorklets for audio in and out | browser |

Optional switches (environment variables): `WHISPER_MODEL=small.en` (better in loud noise, +0.12 s), `TTS_VOICE=kokoro` (Kokoro-82M on the GPU, more natural, +0.3 s), `VLM_MODEL`, `BARGE_IN_FRAMES`, `FORCE_CPU=1`.

## Run it

Echo checks the computer when it starts and picks the best mode by itself.

| Computer | First sound after you stop |
|---|---|
| NVIDIA GPU with 6 GB or more | **about 0.3 to 0.4 s** (measured) |
| Apple Silicon Mac (M1 or newer) | not measured, around 1 s expected |
| Any laptop or PC, CPU only | **about 5 s** (measured, locally and in Docker) |

Answers are equally correct in every mode (100% on the picture tests on GPU and CPU); only the speed changes. You need at least 8 GB of RAM and about 4 GB of free disk.

**Option A: Docker (any computer).** Needs [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```
docker compose --profile cpu up --build      # any laptop or PC
docker compose --profile gpu up --build      # NVIDIA GPU (needs the NVIDIA container toolkit)
```

**Option B: Windows.** Needs Python 3.11 and [Ollama](https://ollama.com/download), plus an NVIDIA driver if you have an NVIDIA GPU.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
.venv\Scripts\python.exe -m uvicorn server:app
```

**Option C: macOS or Linux.** Needs Python 3.11 and [Ollama](https://ollama.com/download). On a Mac the script installs `llama-server` with Homebrew; on Linux, get it from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) or set `LLAMA_SERVER` to its path.

```
bash setup.sh
.venv/bin/python -m uvicorn server:app
```

Then open http://localhost:8000, click **Start talking**, allow the microphone and camera, and ask something like "What am I holding?". Use laptop speakers or wired headphones, because Bluetooth adds about 0.3 s of delay. The first start downloads about 2 GB of models.

**Share a live link (free, no account).** On Windows, after Option B:

```powershell
powershell -ExecutionPolicy Bypass -File live.ps1
```

This starts Echo, opens a free [Cloudflare quick tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) and prints a link like `https://some-words.trycloudflare.com`. Visitors use their own microphone and camera while the models run on your laptop. The link works only while the window is open, changes every time, and anyone who has it can use Echo.

## Reproduce the numbers

Start the server, then in a second terminal:

```powershell
# test clips are made with the Windows voices (needed once)
powershell -ExecutionPolicy Bypass -File bench\make_questions.ps1
powershell -ExecutionPolicy Bypass -File bench\make_bargein_clips.ps1
powershell -ExecutionPolicy Bypass -File bench\make_vad_clips.ps1

.venv\Scripts\python.exe bench\ttfab_benchmark.py --repeats 4 --label mine    # time to first audio + accuracy
.venv\Scripts\python.exe bench\bargein_benchmark.py --runs 20 --label mine    # barge-in
.venv\Scripts\python.exe bench\vad_benchmark.py                               # voice detection in noise (no server needed)
.venv\Scripts\python.exe bench\frames_benchmark.py                            # frame filter (no server needed)
.venv\Scripts\python.exe bench\latency_report.py --last 20                    # your own live session
```

Each benchmark writes a Markdown and a JSON report to `bench/results/`. The other files there record earlier steps of the speed work, including CPU-only, Docker and live-link runs. Every stage is also logged to `logs/events.jsonl`, so any session can be profiled afterwards.

A plain-language write-up of the project is in [`docs/report.pdf`](docs/report.pdf).

## Project layout

```
server.py              FastAPI app: loads the models, one Session per WebSocket
agent/session.py       the per-connection pipeline: audio loop, voice events, turns, barge-in
agent/vad.py           Silero VAD and the turn detector
agent/stt.py           faster-whisper, with separate lanes for live and final transcripts
agent/keyframes.py     blur and change filter, frame choice per turn
agent/llm.py           runs llama-server (own port, restarted if it stops), streaming and prefill
agent/responder.py     conversation, phrase splitting, speculative answers, speech output
agent/tts.py           Piper (default) and Kokoro voices
agent/hardware.py      picks GPU, Mac or CPU mode
agent/config.py        every setting in one place
static/                the page and its two audio worklets
bench/                 benchmarks and their results
docs/                  diagram, screenshot and project report
setup.ps1, setup.sh    one-command setup for Windows, macOS and Linux
Dockerfile, docker-compose.yml   CPU and GPU containers
live.ps1               public link through a Cloudflare tunnel
```

## Limits

- The 0.5 s target is met only with an NVIDIA GPU. CPU-only computers work, with about 5 s before Echo answers.
- Tested on Windows and with the Docker CPU image. The Mac and Linux setup scripts and the Docker GPU image are written but not tested.
- Whether a question needs the camera is decided by a word list. A small sentence classifier would be the next step.
- English only.

---

Built with the assistance of [Claude Code](https://claude.com/claude-code).
