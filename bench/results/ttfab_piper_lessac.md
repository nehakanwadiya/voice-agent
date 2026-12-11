# TTFAB benchmark: piper_lessac

24 runs (8 test pictures x 3). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 219 | 235 |
| Transcript ready | 343 | 506 |
| Frames ready | 343 | 506 |
| First token | 515 | 678 |
| First clause | 578 | 714 |
| First audio sent (server) | 718 | 850 |
| First audio received (TTFAB) | 722 | 852 |

First Kokoro synthesis took p50 125 / p90 188 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 3/3 | The square is red. |
| count circles | 3/3 | There are three circles in the image. |
| read word | 3/3 | Hello |
| shape | 3/3 | It's a triangle. |
| read number | 3/3 | 42 |
| arrow direction | 3/3 | The arrow is pointing to the right. |
| circle colour | 3/3 | The circle is purple. |
| left shape | 3/3 | the shape on the left is a circle. |
