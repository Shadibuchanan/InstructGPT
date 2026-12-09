Per-prompt difference at each arm's last iteration, each arm averaged over its seeds. The 95% CI resamples prompts only, so it leaves out seed variance; the ppo seed-vs-seed rows show how large that is.

| comparison | seeds | gold_score diff | win_rate diff |
|---|---|---|---|
| rloo - ppo | 1 | -0.170 [-0.335, -0.009] | -0.012 [-0.057, +0.035] |
| dr_grpo - ppo | 1 | -0.256 [-0.417, -0.100] | -0.062 [-0.107, -0.018] |
| ppo seed 1 - seed 2 | 1 | -0.134 [-0.314, +0.053] | -0.047 [-0.102, +0.004] |

Mean gold score by response length in tokens (responses), pooled over seeds.

| arm | iteration | 0-29 | 30-39 | >= 40 |
|---|---|---|---|---|
| ppo | 0 | 4.06 (93) | 4.48 (119) | 4.38 (44) |
| ppo | 256 | 6.96 (40) | 7.59 (205) | 7.67 (267) |
| rloo | 256 | 6.44 (10) | 7.11 (133) | 7.84 (113) |
| dr_grpo | 256 | 6.27 (24) | 7.30 (130) | 7.61 (102) |
