Per-prompt difference at each arm's last iteration, each arm averaged over its seeds. The 95% CI resamples prompts only, so it leaves out seed variance; the ppo seed-vs-seed rows show how large that is.

| comparison | seeds | gold_score diff | win_rate diff |
|---|---|---|---|
| rloo - ppo | 1 | -0.215 [-0.354, -0.078] | -0.016 [-0.053, +0.021] |
| dr_grpo - ppo | 1 | -0.222 [-0.347, -0.099] | -0.045 [-0.082, -0.010] |
| ppo seed 1 - seed 2 | 1 | -0.134 [-0.314, +0.053] | -0.047 [-0.102, +0.004] |

Mean gold score by response length in tokens (responses), pooled over seeds.

| arm | iteration | 0-29 | 30-39 | >= 40 |
|---|---|---|---|---|
| ppo | 0 | 4.06 (93) | 4.48 (119) | 4.38 (44) |
| ppo | 256 | 6.96 (40) | 7.59 (205) | 7.67 (267) |
| rloo | 256 | 5.99 (35) | 7.14 (242) | 7.80 (235) |
| dr_grpo | 256 | 6.29 (49) | 7.36 (238) | 7.58 (225) |
