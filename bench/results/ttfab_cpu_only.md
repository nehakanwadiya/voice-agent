# TTFAB benchmark: cpu_only

8 runs (8 test pictures x 1). All times in ms after t0, the end of the user's real speech.

| Stage | p50 | p90 |
|---|---|---|
| End of turn decided | 31 | 31 |
| Transcript ready | 2312 | 2710 |
| Frames ready | 2312 | 2710 |
| First token | 4961 | 5362 |
| First clause | 5125 | 5525 |
| First audio sent (server) | 5274 | 5714 |
| First audio received (TTFAB) | 5268 | 5719 |

First voice synthesis took p50 156 / p90 181 ms.

## Visual-verbal accuracy: 100.0%

| Test | Correct | Example answer |
|---|---|---|
| square colour | 1/1 | The square is red. |
| count circles | 1/1 | There are three circles. |
| read word | 1/1 | Hello |
| shape | 1/1 | A triangle. |
| read number | 1/1 | 42 |
| arrow direction | 1/1 | The arrow is pointing to the right. |
| circle colour | 1/1 | The circle is purple. |
| left shape | 1/1 | the shape on the left is a circle. |
