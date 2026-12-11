# Live latency (30 answers, 9 barge-ins)

Milliseconds after the user stopped speaking (answers) or started speaking (barge-in).

| Stage | p50 | p90 | max | n |
|---|---|---|---|---|
| End of turn decided | 234 | 235 | 250 | 30 |
| Transcript ready | 632 | 808 | 1234 | 30 |
| First token | 704 | 868 | 1281 | 30 |
| First clause | 758 | 1019 | 1468 | 30 |
| First audio sent (TTFAB) | 1399 | 1837 | 2515 | 30 |
| First audio heard in the browser | 1466 | 1981 | 2569 | 30 |
| Barge-in: sound stopped (heard) | 81 | 85 | 91 | 9 |

Answers with first audio under 500 ms: 0/30.
