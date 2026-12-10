# Experiment plan

## The question

InstructGPT trains its policy with PPO, which needs a learned critic the size of the policy. Ahmadian et al. ("Back to Basics", 2024) reported that RLOO, a critic-free method, beat PPO by about 10 win-rate points on TL;DR at 6.9B. Huang et al. (2024) then showed how much PPO's results depend on 20-plus implementation details. Nobody has compared the two at 1B with a carefully tuned PPO.

**Does removing PPO's critic match or beat a Huang-tuned PPO on gold reward at matched KL, at 1B on TL;DR?**

The project wins either way. If RLOO wins, it removes a whole model and its memory for free. If PPO wins, that is evidence that the earlier comparison used an under-tuned PPO. The full case for this choice is in [research/report.md](research/report.md), under "Five testable modifications".

## Arms

Every arm shares the SFT checkpoint, the proxy RM, the prompts, `kl_coef`, the sampling temperature, the 53-token cap and the number of generated samples per iteration. Only the advantage estimator changes. [design.md](design.md) defines each estimator.

| Arm | Config | Critic | Samples per prompt | Expected result |
|---|---|---|---|---|
| PPO (baseline) | `configs/rl/ppo.yaml` | yes | 1 | The InstructGPT reference point |
| RLOO | `configs/rl/rloo.yaml` | no | 4 | Equal or higher gold reward at matched KL, about 16 GB less memory |
| Dr. GRPO | `configs/rl/dr_grpo.yaml` | no | 4 | Close to RLOO, because both use a mean baseline |
| GRPO (optional) | `configs/rl/grpo.yaml` | no | 4 | Faster growth in length and KL, because dividing by the group std amplifies small reward gaps |
| REINFORCE++ (optional) | `configs/rl/reinforce_pp.yaml` | no | 4 | Between PPO and RLOO |

The three main arms are PPO, RLOO and Dr. GRPO. Add the optional arms only if the pilot shows budget to spare.

## Measurements

The primary metric is gold reward against KL. Each run saves a checkpoint every `save_every` iterations. `igpt.evaluate` scores each checkpoint with the 6.9B gold RM and measures the KL to the SFT model. Plotting gold reward against KL for every checkpoint gives each arm a frontier. Compare the frontiers at matched KL, not the final points. A method that only travels further along the same frontier has not improved anything (Gao et al. 2023).

Secondary metrics:

- **Win rate against the human reference summary**, judged by the gold RM. An LLM-judge win rate on a 200-prompt subset can confirm it later.
- **Response length**, because length can fake a win.
- **Cost:** peak GPU memory and wall-clock time per arm. These are results in their own right.
- **Stability:** KL blow-ups, clip fraction and approximate KL per seed. Huang et al. saw some 1B PPO seeds drift to KL 50 to 85.

Use 3 seeds per arm and 512 eval prompts. `igpt.analyze` reports two-level bootstrap confidence intervals that resample seeds and then prompts. At 512 prompts, a win rate near 50% has a 95% interval of about ±4.4 points. Treat any smaller difference as a tie unless the paired per-prompt comparison separates it.

## Phases

1. **Verify the cluster.** Fill in the table in [pace-ice.md](pace-ice.md). Nothing below has a budget until this is done.
2. **Pilot.** Run 8,192 episodes of PPO and of RLOO. Measure seconds per iteration, peak memory and GPU-hours per 1,000 episodes. Check that gold reward rises and the KL stays bounded. Check that one iteration takes well under 300 seconds, because the walltime warning is 300 seconds. Also run PPO for 4 iterations with `dtype=bfloat16` and with `dtype=float32`, and compare `approxkl` and `clipfrac` at iteration 1 in `metrics.jsonl`. If bf16 shows `clipfrac` far above fp32 before the policy has moved, use `dtype=float32` for every arm and budget for the slower runs. [design.md](design.md) explains why.
3. **Baseline.** Run PPO with 3 seeds. Check it against Huang et al.: scores should rise, KL should grow smoothly, and outputs should still end with EOS.
4. **Modification.** Run RLOO and Dr. GRPO with 3 seeds each.
5. **Evaluate.** Score every checkpoint with the gold RM.
6. **Analyze.** Produce the frontier plot, the results table with confidence intervals, and the cost table.

## Budget

These numbers are estimates. The pilot replaces them with measurements.

| Item | Estimate |
|---|---|
| SFT and RM | 0 GPU-h when reusing the `trl-lib` checkpoints. About 1 GPU-h each to train your own. |
| One RL run of 131k episodes at 1B on one A100 80 GB | 8 to 15 GPU-h (estimate) |
| Three arms with 3 seeds each | 72 to 135 GPU-h |
| Evaluating all checkpoints | about 1 GPU-h per run |

On 2026-12-02 the cluster showed no GPU-hour cap, so the binding limit is queue time, not an allocation. If the queue makes the full plan too slow, cut it in this order. First, cut `total_episodes` to 32k. Second, run PPO and RLOO only. Third, drop to 2 seeds and report the result as preliminary.

## Follow-up modifications the repo already supports

These rank 2 to 5 in the research report. Each reuses the baseline from this plan.

- **On-policy DPO.** Use `trl dpo --config configs/dpo.yaml` on human pairs, then on pairs sampled from the SFT model and labeled by the proxy RM. This tests the claim that on-policy sampling explains PPO's edge.
- **RM ensembles.** Huang et al. published 4 seeds of each RM size on revision branches (see [design.md](design.md)). Averaging them, or using their minimum, is a cheap robust-RM arm. The best-of-n-only version needs about 10 GPU-h.
- **Length-debiased RM.** Add a length penalty to the score, or train with ODIN's decorrelation loss.
- **KL placement.** Compare KL in the reward against KL in the loss (k3), inside the same RL loop.

## What feeds the report and video

| Report section | Source |
|---|---|
| Background | [research/report.md](research/report.md) and the notes in [research/notes/](research/notes/) |
| Modification | [design.md](design.md), estimator table |
| Experimental setup | `configs/rl/*.yaml` and the Arms and Measurements sections above |
| Results | `igpt.analyze` output: frontier plot, results table, cost table |
| Discussion | Per-seed stability, length, and whether the RLOO gap survives a tuned PPO |

## Open decisions for the team

- **Dataset.** TL;DR is the default, because it has public SFT, RM and gold checkpoints and a published 1B recipe. HH-RLHF would need your own SFT and RM, which adds about 2 GPU-h and makes the gold RM harder to choose.
- **Scope.** Rank 1 alone is enough for the project. Add a second modification only if the pilot shows budget for it.
