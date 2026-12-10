# VAD benchmark

Silero VAD (ONNX, CPU), 32 ms windows, speech threshold 0.5, end of turn after 200 ms of silence, turns under 250 ms ignored. 24 synthetic speech clips (Windows voices) with known start and end.
Onset delay includes the 32 ms it takes to fill one window. End delay is measured from the real end of speech, so it includes the 200 ms silence rule.

## Speech clips

| Condition | Detected | Onset p50 / p90 (ms) | End p50 / p90 (ms) | Splits | False turns |
|---|---|---|---|---|---|
| clean | 100.0% | 32 / 53 | 287 / 310 | 12 | 0 |
| white 20 dB | 100.0% | 42 / 54 | 288 / 301 | 12 | 0 |
| white 10 dB | 100.0% | 42 / 61 | 282 / 308 | 12 | 0 |
| white 5 dB | 100.0% | 43 / 100 | 279 / 301 | 12 | 0 |
| white 0 dB | 100.0% | 64 / 103 | 251 / 293 | 12 | 0 |
| pink 20 dB | 100.0% | 42 / 54 | 287 / 301 | 12 | 0 |
| pink 10 dB | 100.0% | 42 / 61 | 286 / 308 | 12 | 0 |
| pink 5 dB | 100.0% | 52 / 83 | 281 / 311 | 12 | 0 |
| pink 0 dB | 100.0% | 64 / 115 | 287 / 322 | 12 | 0 |
| clicks 10 dB | 100.0% | 42 / 54 | 279 / 298 | 12 | 0 |

## Noise only (60 s each, no speech)

| Noise | Level (dBFS) | Raw triggers / min | False turns / min, no blip filter | False turns / min, with filter |
|---|---|---|---|---|
| white | -40 | 0.0 | 0.0 | 0.0 |
| white | -30 | 0.0 | 0.0 | 0.0 |
| white | -20 | 0.0 | 0.0 | 0.0 |
| pink | -40 | 0.0 | 0.0 | 0.0 |
| pink | -30 | 0.0 | 0.0 | 0.0 |
| pink | -20 | 0.0 | 0.0 | 0.0 |
| clicks | -40 | 0.0 | 0.0 | 0.0 |
| clicks | -30 | 0.0 | 0.0 | 0.0 |
| clicks | -20 | 0.0 | 0.0 | 0.0 |
