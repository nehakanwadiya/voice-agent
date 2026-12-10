# Frame filtering benchmark (synthetic scene)

196 frames at 4 fps. Live setting: change threshold 6.0. Tokens assume 448 px wide frames at about one token per 32x32 pixels. Error = mean pixel difference (0-255) between a frame and the newest kept keyframe.

| Change threshold | Keyframes | Kept % | Tokens/min kept | Tokens/min all frames | Saved per turn % | Error p50 | Error p95 | States kept | Blurry dropped % | Sharp dropped % |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 28 | 14.3 | 5280 | 36960 | 91.9 | 0.28 | 1.91 | 5/5 | 91.7 | 2.7 |
| 4 | 28 | 14.3 | 5280 | 36960 | 91.9 | 0.28 | 1.92 | 5/5 | 91.7 | 2.7 |
| 6 | 16 | 8.2 | 3017 | 36960 | 92.6 | 0.28 | 5.16 | 5/5 | 91.7 | 2.7 |
| 8 | 15 | 7.7 | 2829 | 36960 | 92.6 | 0.28 | 5.17 | 5/5 | 91.7 | 2.7 |
| 12 | 11 | 5.6 | 2074 | 36960 | 92.6 | 0.28 | 5.92 | 5/5 | 91.7 | 2.7 |
| 16 | 10 | 5.1 | 1886 | 36960 | 92.6 | 0.28 | 10.51 | 5/5 | 91.7 | 2.7 |
