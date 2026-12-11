# Echo: design and results report

## Goal

Build a streaming multimodal voice assistant that takes continuous camera frames and
microphone audio, reasons over both, and answers with speech, with a time to first
audio byte (TTFAB) under 500 ms after the user finishes speaking, and barge-in under
150 ms. Everything had to be free, open source and run on one laptop (RTX 3050 6 GB).

## Results

| Metric | Target | Result |
|---|---|---|
| TTFAB, camera questions (32 runs) | < 500 ms | 319 ms p50, 386 ms p90 |
| Visual-verbal accuracy (8 picture tests x 4) | high | 100% |
| Barge-in, stop message at the page (20 runs) | < 150 ms | 70 ms p50, 105 ms p90, max 124 ms |
| Audio leaked after a barge-in | 0 | 0 |
| Image tokens saved by the frame filter | - | 86 to 93% per turn |
| VAD detection in white/pink noise down to 0 dB | - | 100%, 0 false turns |

## Architecture in one paragraph

The browser streams 32 ms PCM frames and 4 fps JPEG frames over one WebSocket with a
small binary header, and applies backpressure by dropping video, never audio. On the
server, each connection runs an asyncio pipeline driven by voice events: Silero VAD
feeds a turn detector, faster-whisper transcribes on the GPU in two lanes (live text
and final text, so live text never delays the final one), a keyframe filter keeps
only sharp frames that show a change, and the responder streams Qwen3-VL 2B tokens
into a clause splitter and the Piper voice. Speech goes back as 16-bit PCM chunks
to an AudioWorklet player that can flush its queue within one 5 ms block.

## What made it fast

Measured TTFAB on camera questions went from 1.40 s (first working version) to 0.32 s.

| Step | TTFAB p50 |
|---|---|
| First working pipeline (Kokoro voice, small.en, no overlap; live session) | 1.40 s |
| Kokoro STFT moved to the GPU, tuned cuDNN search | 1.03 s |
| Piper lessac voice on CPU (0.13 s per phrase vs 0.39 s) | 0.72 s |
| Camera pictures prefilled into the model while the user talks | 0.54 s |
| Faster whisper settings, first clause capped at 5 words | 0.50 s |
| Answer started during the end-of-turn pause (speculative, released on confirmation) + whisper base.en | **0.32 s** |

The two ideas that mattered most:

1. **Work before the turn ends.** Picture prefill during speech removes about 120 ms of
   image reading. Speculative answering hides speech-to-text, the first token and the
   first synthesis behind the 200 ms end-of-turn silence. When the user talks on, the
   answer is dropped unheard and the conversation state is restored.
2. **Measure every stage.** Each turn logs end of turn, transcript, first token, first
   clause, first synthesis and first audio. That showed, for example, that a single
   page message was making the speculative answer wait, and that live slowdowns came
   from a full system disk, not from the code.

## Trade-offs and decisions

- **2B vision model** instead of a bigger one: it fits next to whisper on a 6 GB card,
  and with small images (at most 256 tokens each) its first token comes in about 30 ms.
- **Piper instead of Kokoro** as the default voice: slightly less natural, but 3 times
  faster on the CPU and it leaves the GPU free. Kokoro stays available.
- **whisper base.en instead of small.en:** 0.10 s instead of 0.22 s. Same text on clean
  speech; 4 of 32 clips differ slightly in loud noise (5 dB SNR).
- **Camera gating by a word list:** always attaching pictures made small talk worse, and
  asking the 2B model to decide was right only 19 to 23 times out of 28.
- **Speculative answers** cost some GPU work when the user pauses mid-sentence, but
  they are never heard.

## Robustness

Heartbeat and automatic reconnect, backpressure on video, blip filter for clicks,
blurry frame rejection, log rotation, and the vision model server runs on its own
free port and is restarted automatically if it stops.

## What I would do next

A sentence-embedding classifier for camera use, a learned end-of-turn detector to
shorten the 200 ms silence, a Docker image for Linux GPUs, and a hosted demo.
