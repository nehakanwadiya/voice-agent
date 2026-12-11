# Barge-in benchmark: 2_windows

20 interruptions, 20 while Nova was speaking. Times in ms from the first audible sample of the interruption.

| Stage | p50 | p90 | max |
|---|---|---|---|
| Voice detector fired | 35 | 59 | 59 |
| Stop message at the page | 86 | 94 | 102 |

Under 150 ms: 20/20. Speech packets that leaked after the stop: 0. Failed runs: 0.

A real page then silences the speaker within one 5 ms audio block, plus the speaker's own output latency (measured live as barge_in_stopped).
