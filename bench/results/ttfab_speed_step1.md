# TTFAB benchmark: speed_step1

24 runs (8 test pictures x 3). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 234 | 250 |
| Transcript ready | 290 | 620 |
| Frames ready | 290 | 620 |
| First token | 461 | 761 |
| First clause | 547 | 797 |
| First audio sent (server) | 4805 | 5104 |
| First audio received (TTFAB) | 4816 | 5102 |

First Kokoro synthesis took p50 4180 / p90 4420 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 3/3 | The square is red. |
| count circles | 3/3 | There are three circles. |
| read word | 3/3 | Hello |
| shape | 3/3 | It's a triangle. |
| read number | 3/3 | 42 |
| arrow direction | 3/3 | The arrow is pointing to the right. |
| circle colour | 3/3 | The circle is purple. |
| left shape | 3/3 | the shape on the left is a circle. |
