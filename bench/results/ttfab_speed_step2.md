# TTFAB benchmark: speed_step2

24 runs (8 test pictures x 3). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 242 | 265 |
| Transcript ready | 336 | 550 |
| Frames ready | 344 | 550 |
| First token | 508 | 722 |
| First clause | 578 | 776 |
| First audio sent (server) | 1024 | 1230 |
| First audio received (TTFAB) | 1031 | 1245 |

First Kokoro synthesis took p50 391 / p90 532 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 3/3 | The square is red. |
| count circles | 3/3 | Three |
| read word | 3/3 | Hello |
| shape | 3/3 | It is a triangle. |
| read number | 3/3 | 42 |
| arrow direction | 3/3 | The arrow is pointing to the right. |
| circle colour | 3/3 | The circle is purple. |
| left shape | 3/3 | the shape on the left is a circle. |
