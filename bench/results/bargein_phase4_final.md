# Barge-in benchmark: phase4_final

20 interruptions, 20 while Echo was speaking. Times in ms from the first audible sample of the interruption.

| Stage | p50 | p90 | max |
|---|---|---|---|
| Voice detector fired | 53 | 74 | 88 |
| Stop message at the page | 70 | 105 | 124 |

Under 150 ms: 20/20. Speech packets that leaked after the stop: 0. Failed runs: 0.

A real page then silences the speaker within one 5 ms audio block, plus the speaker's own output latency (measured live as barge_in_stopped).
