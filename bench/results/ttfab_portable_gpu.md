# TTFAB benchmark: portable_gpu

32 runs (8 test pictures x 4). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 219 | 235 |
| Transcript ready | 156 | 281 |
| Frames ready | 156 | 281 |
| First token | 195 | 342 |
| First clause | 250 | 390 |
| First audio sent (server) | 398 | 483 |
| First audio received (TTFAB) | 394 | 480 |

First voice synthesis took p50 125 / p90 155 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 4/4 | The square is red. |
| count circles | 4/4 | There are three circles in the image. |
| read word | 4/4 | Hello |
| shape | 4/4 | It is a triangle. |
| read number | 4/4 | 42 |
| arrow direction | 4/4 | The arrow is pointing to the right. |
| circle colour | 4/4 | The circle is purple. |
| left shape | 4/4 | the shape on the left is a circle. |
