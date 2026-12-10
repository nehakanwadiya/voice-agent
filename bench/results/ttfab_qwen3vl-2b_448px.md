# TTFAB benchmark: qwen3vl-2b_448px

24 runs (8 test pictures x 3). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 219 | 235 |
| Transcript ready | 454 | 531 |
| Frames ready | 454 | 531 |
| First token | 625 | 703 |
| First clause | 696 | 776 |
| First audio sent (server) | 1188 | 1287 |
| First audio received (TTFAB) | 1189 | 1289 |

First Kokoro synthesis took p50 484 / p90 511 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 3/3 | The square is red. |
| count circles | 3/3 | There are three circles in the image. |
| read word | 3/3 | Hello |
| shape | 3/3 | This is a triangle. |
| read number | 3/3 | 42 |
| arrow direction | 3/3 | The arrow is pointing to the right. |
| circle colour | 3/3 | The circle is purple. |
| left shape | 3/3 | the shape on the left is a circle. |
