# TTFAB benchmark: docker_cpu

8 runs (8 test pictures x 1). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 32 | 38 |
| Transcript ready | 998 | 1659 |
| Frames ready | 998 | 1659 |
| First token | 4398 | 5176 |
| First clause | 4572 | 5374 |
| First audio sent (server) | 4747 | 5653 |
| First audio received (TTFAB) | 4754 | 5664 |

First voice synthesis took p50 206 / p90 315 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 1/1 | The square is red. |
| count circles | 1/1 | Three |
| read word | 1/1 | Hello |
| shape | 1/1 | This is a triangle. |
| read number | 1/1 | 42 |
| arrow direction | 1/1 | The arrow is pointing to the right. |
| circle colour | 1/1 | The circle is purple. |
| left shape | 1/1 | The shape on the left is a circle. |
