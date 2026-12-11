# TTFAB benchmark: echo_lessac_prefill

24 runs (8 test pictures x 3). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 234 | 250 |
| Transcript ready | 281 | 402 |
| Frames ready | 281 | 406 |
| First token | 320 | 448 |
| First clause | 374 | 511 |
| First audio sent (server) | 540 | 698 |
| First audio received (TTFAB) | 544 | 708 |

First Kokoro synthesis took p50 156 / p90 250 ms.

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
