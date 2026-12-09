Per-prompt difference at each arm's last iteration, each arm averaged over its seeds. The 95% CI resamples prompts only, so it leaves out seed variance; the ppo seed-vs-seed rows show how large that is.

| comparison | seeds | gold_score diff | win_rate diff |
|---|---|---|---|
| rloo - ppo | 1 | +0.080 [-0.177, +0.335] | +0.008 [-0.059, +0.078] |

Mean gold score by response length in tokens (responses), pooled over seeds.

| arm | iteration | 0-29 | 30-39 | >= 40 |
|---|---|---|---|---|
| ppo | 0 | 4.06 (93) | 4.48 (119) | 4.38 (44) |
| ppo | 16 | 5.76 (157) | 5.79 (78) | 6.02 (21) |
| rloo | 16 | 5.79 (65) | 5.97 (119) | 5.76 (72) |
