# Echo: a real-time voice and vision assistant

*Project report, Wipro challenge, December 2026*

**Code:** [github.com/nehakanwadiya/voice-agent](https://github.com/nehakanwadiya/voice-agent)

## 1. The goal

Build an assistant that watches your camera, listens to your microphone and
answers out loud, fast enough to feel like a conversation:

- start speaking **under 500 ms** after you stop talking, also for questions about the camera
- stop speaking **under 150 ms** when you interrupt (barge-in)
- answers that match what the camera shows

Constraints: one laptop (RTX 3050 with 6 GB of video memory, Windows 11), and only
free, open-source models that run locally. No paid or cloud APIs.

## 2. Results

| What | Target | Result |
|---|---|---|
| First sound after you stop, camera questions (32 runs) | under 500 ms | **319 ms** typical, 386 ms for the slowest tenth |
| Answers that match the picture (8 tests x 4) | high | **100%** |
| Stop when interrupted (20 runs) | under 150 ms | **70 ms** typical, 124 ms worst, 20 of 20 |
| Speech heard after an interruption | none | **0** audio packets |
| Picture data saved by the frame filter | | **86 to 93%** less |
| Speech detected in loud noise (down to 0 dB) | | **100%**, no false starts |

## 3. How it works

![How Echo works](architecture.png)

1. The browser sends microphone audio (every 32 ms) and camera pictures (4 per
   second) to the server over one WebSocket connection.
2. **Voice detection** (Silero VAD) notices when you start and stop talking.
3. **Frame filter:** blurry pictures and pictures that look like the previous one are
   dropped. Only up to 3 sharp, different pictures go to the vision model.
4. **Speech to text** (Whisper base.en on the GPU) writes down what you said.
5. **Vision model** (Qwen3-VL 2B) reads your words and the pictures and writes the answer word by word.
6. **Text to speech** (Piper) turns the first few words into sound right away, so
   Echo starts talking before the full answer is written.
7. If you talk while Echo speaks, everything stops and the browser empties its sound buffer.

Every step logs its timing, so each answer can be checked afterwards.

## 4. The four phases

**Phase 1: streaming and voice detection.** One WebSocket with a small binary header
carries audio, pictures and Echo's voice. A heartbeat measures the delay and the
page reconnects by itself. Voice detection was tested on 24 clips in clean audio,
white noise, pink noise and clicks: every turn was found, with no false turns.

| Background | Turns found | Start noticed after (typical) | False turns |
|---|---|---|---|
| Clean | 100% | 32 ms | 0 |
| White noise, 10 dB | 100% | 42 ms | 0 |
| White noise, 0 dB (as loud as the voice) | 100% | 64 ms | 0 |
| Pink noise, 0 dB | 100% | 64 ms | 0 |
| Clicks | 100% | 42 ms | 0 |

**Phase 2: frame filter.** Each picture is checked for blur and compared with the last
kept picture. Only real changes are kept. This sends 86 to 93% less picture data
to the model while keeping every distinct scene.

| Test video | Picture data saved per question | Distinct scenes kept |
|---|---|---|
| Recorded webcam video | 86 to 87% | all |
| Test video with 5 known scenes and blurry frames | 92 to 93% | 5 of 5 |

Blurry frames: 92% were dropped, while only 3% of sharp frames were wrongly dropped.

**Phase 3: fast answers.** The first working version needed 1.40 s to start talking.
The table shows the steps that brought it to 0.32 s.

| Step | First sound |
|---|---|
| First working version (live) | 1.40 s |
| Voice model's slow part moved to the GPU | 1.03 s |
| Faster voice: Piper instead of Kokoro | 0.72 s |
| Pictures read by the model *while you are still talking* | 0.54 s |
| Faster speech-to-text settings, shorter first phrase | 0.50 s |
| Answer prepared during the short pause after you stop, plus a faster Whisper model | **0.32 s** |

The biggest idea: do the work **before** you finish. Echo waits 200 ms of silence to
be sure you are done. Instead of waiting idle, it already writes and voices the
answer during that pause, and only plays it once the turn is confirmed. If you keep
talking, the prepared answer is thrown away unheard.

Where the time goes today, measured from the moment you stop talking (typical / slowest tenth):

| Step | Done after |
|---|---|
| Your words written down | 141 / 172 ms |
| First word from the vision model | 172 / 203 ms |
| First short phrase ready for the voice | 204 / 265 ms |
| Sure that you have finished (200 ms of silence) | 234 / 249 ms |
| **First sound reaches the browser** | **319 / 386 ms** |

Answer quality was checked at the same time with 8 test pictures (colour of a
square, counting circles, reading a word and a number, shapes, arrow direction).
All 32 answers were right, for example "There are three circles." and
"The arrow is pointing to the right."

**Phase 4: barge-in.** When you talk over Echo (about 64 ms of voice), the server
cancels the answer, drops queued audio and tells the page to stop. The page empties
its sound buffer within 5 ms. Stop time: 70 ms typical, all 20 tests under 150 ms.

| Step after you start talking over Echo | Typical | Slowest tenth | Worst |
|---|---|---|---|
| Voice detected | 53 ms | 74 ms | 88 ms |
| Stop message reaches the page | 70 ms | 105 ms | 124 ms |

## 5. Using Echo

The page shows the camera in the middle, Echo's "echo strings" that move when you or
Echo speak, the live transcript and conversation, and the timings of the last answer.
Echo remembers the last 8 exchanges and facts you tell it (such as your name), gives
short answers by default, and gives full answers when you ask for a recipe or steps.
It has no internet, and says so instead of making up news.

## 6. Choices and trade-offs

- **Small 2B vision model:** it fits next to Whisper on a 6 GB card and answers fast.
  A bigger model would be smarter but too slow and too large for this laptop.
- **Piper voice instead of Kokoro:** a little less natural, but 3 times faster.
  Kokoro is still available as an option.
- **Whisper base.en instead of small.en:** twice as fast, same text on clean speech,
  slightly worse in very loud noise.
- **Camera use decided by a word list** (words like "see", "holding", "colour"). Sending
  pictures with every question made normal chat worse, and letting the small model
  decide was right only about 4 times out of 5.

## 7. Limits

- Tested only on Windows with an NVIDIA GPU. Without a GPU the vision model is too slow.
- The camera word list can miss unusual phrasings.
- No Docker image or online demo link yet; it runs locally after one setup command.
- English only.

## 8. Next steps

- Replace the word list with a small meaning-based classifier.
- A smarter end-of-turn detector, to shorten the 200 ms wait.
- A Docker image for Linux and a hosted demo.

## How to run it

```
powershell -ExecutionPolicy Bypass -File setup.ps1
.venv\Scripts\python.exe -m uvicorn server:app
```

Then open http://localhost:8000 and click **Start talking**. The README in the
[GitHub repository](https://github.com/nehakanwadiya/voice-agent) explains how to rerun every benchmark.
