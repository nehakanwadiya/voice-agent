# Speed work: where we stopped (2026-12-11, about 2:30 AM)

Nothing below is committed yet. Nothing is running.

## Done (uncommitted)
- Voice (Kokoro): the model's STFT step ran on the CPU; `agent/kokoro_gpu.py`
  replaces it with an equal GPU convolution (checked: same numbers to 1e-5).
  The converted model is made once at start-up: `models/kokoro/kokoro-v1.0-gpu.onnx`.
  Needs the new requirement `onnx==1.19.1`.
- Speech-to-text starts the moment the user goes quiet (an "early" job);
  used if the turn really ended there, dropped if they talk on.
- Live text and final text run in two lanes (Whisper `num_workers=2`), so a
  live job no longer delays the final transcript.
- llama-server is tied to the agent with a Windows job object, so it always
  closes with it (uvicorn --reload used to kill the worker without cleanup).
- Benchmark on a clean server (before the last two items): first sound p50
  1.19 s -> 0.87 s, transcript 0.45 -> 0.29 s, accuracy 100%
  (`bench/results/ttfab_speed_step1.md`).

## The slow-voice bug (found)
With cuDNN algorithm search DEFAULT, Kokoro took 4-6 s per phrase in a server
started from a normal terminal (as the user does), but 0.35 s when started from
Claude's tools. Profiling showed the time was all in Conv ("fallback mode").
EXHAUSTIVE + max workspace + pad_to_nc1d was fast in both (0.39 s), so
`agent/tts.py` is back on those settings. Warm-up in a terminal-style process
is now 2.5 s again (was 12 s).

## Next steps
1. Start the server the normal way, re-run `python bench/ttfab_benchmark.py --repeats 3 --label speed_step2`.
2. Live test by the user, then `python bench/latency_report.py --last 20`.
3. Ask to commit Phase 4 locally (no push).
4. Remaining gap to 0.5 s: Kokoro ~0.36 s for the first phrase, model ~0.2 s.
   Ideas: shorter first phrase, faster Whisper model (compare accuracy),
   start the answer before the turn is confirmed.
- Clean-up to do: `models/kokoro/kokoro-v1.0.fp16-gpu.onnx` is an old
  experiment (slower), can be deleted with OK.
