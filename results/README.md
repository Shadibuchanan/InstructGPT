# Results

These are the outputs of every finished run. PPO and the pilot ran on PACE-ICE. RLOO and Dr. GRPO ran on GTRI ICE, because PACE could not give them GPUs. Everything was copied here on 2026-12-08. Checkpoints are not included, since each one is 1.9 GB.

| Folder | Contents |
|---|---|
| `full/` | Full-length runs: 256 iterations, 131,072 episodes. PPO seeds 1 and 2, RLOO seed 1, Dr. GRPO seed 1. |
| `pilot/` | Pilot runs: 16 iterations, 8,192 episodes, seed 0. One PPO and one RLOO run at matched samples. |
| `<run>/config.yaml` | The resolved config, with provenance (git commit, GPU, torch, transformers and trl versions). |
| `<run>/metrics.jsonl` | One row per training iteration, scored by the proxy RM the policy trains against. |
| `<run>/eval/iter-*.jsonl` | Gold-RM scoring of each checkpoint on 256 validation prompts. Each row holds one prompt's response, its gold and proxy scores, its KL to the SFT policy, and whether it beats the human reference summary. |
| `*/analysis/` | Output of `python -m igpt.analyze`: `table.md`, `summary.csv` (every checkpoint), `paired.md` (each arm against PPO on the same prompts, and gold score by response length) and `gold_vs_kl.png`. |
| `logs/` | Slurm logs of every job, including the failed ones. |

## How the scoring was run

The PPO and pilot `eval/` files were produced on PACE CPU nodes with:

```bash
python -m igpt.evaluate --run <run> --device cpu --dtype float32 --num-prompts 256
```

The RLOO and Dr. GRPO `eval/` files were produced on one A100 80 GB on ICE with:

```bash
python -m igpt.evaluate --run <run> --dtype float32 --num-prompts 256 --no-init
```

The prompts are the first 256 of a fixed permutation (seed 0) of the TL;DR validation split (`eval_split` in `configs/rl/base.yaml`), so every checkpoint of every run is scored on the same prompts. Iteration 0 is the SFT policy, which all arms share. It is scored once, in `full/ppo-s1` and `pilot/ppo-s0`.

GPU and CPU scoring agree. The gold score of each human reference summary does not depend on the policy, so it is a direct check: over the 256 prompts, it differs between the CPU-scored `full/ppo-s1` and the GPU-scored `full/rloo-s1` by at most 8.3e-5.

## Findings so far

Final checkpoints, iteration 256, with 95% bootstrap confidence intervals:

| Arm | Seeds | Gold score | Win rate | KL |
|---|---|---|---|---|
| PPO | 2 | 7.58 [7.40, 7.77] | 80.9% [76.0, 85.4] | 23.5 [22.4, 24.6] |
| RLOO | 1 | 7.41 [7.15, 7.65] | 79.7% [75.0, 84.8] | 25.0 [23.5, 26.5] |
| Dr. GRPO | 1 | 7.32 [7.09, 7.54] | 74.6% [69.1, 79.7] | 25.9 [24.3, 27.5] |

- PPO, 2 seeds: gold score 4.31 → 7.58 and win rate against the reference 20% → 81% at KL 23.5. The gold score levels off after about iteration 128. Seeds agree within the confidence intervals.
- At matched samples, PPO has the highest point estimates of gold score and win rate, at the lowest KL. The confidence intervals of all three arms overlap. RLOO and Dr. GRPO have one seed each, so their intervals cover prompt variance only, not seed variance.
- Compared prompt by prompt (`full/analysis/paired.md`), Dr. GRPO scores 0.26 gold [0.10, 0.42] and 6.2 win-rate points [1.8, 10.7] below PPO. RLOO scores 0.17 gold [0.01, 0.34] below PPO, and its win rate is within 1.2 points. The two PPO seeds differ by 0.13 gold [−0.05, 0.31] from each other, so seed variance is as large as the RLOO gap. With one seed, the RLOO gap may be seed noise. The Dr. GRPO gap is larger than PPO's seed gap, but a second seed is needed to confirm it.
- The gain over SFT is not a length effect. Responses grow from 33 to about 39 tokens, but within every length bin PPO beats SFT by about 3 gold points, for example 7.59 against 4.48 at 30 to 39 tokens (`full/analysis/paired.md`).
- RLOO and Dr. GRPO end at a KL 1.4 and 2.4 higher than PPO. At a similar KL the arms are close: RLOO's final checkpoint (KL 25.0, gold 7.41) matches PPO's iteration 128 (KL 25.1, gold 7.38).
- Early in training PPO leads by more. At iteration 32, PPO reaches gold 6.83 at KL 17.3, RLOO 6.36 at KL 17.1, and Dr. GRPO 6.65 at KL 19.6.
- Pilot at 8,192 samples, 1 seed each: RLOO reaches gold 5.87, win rate 44.5% at KL 5.8. PPO reaches gold 5.79, win rate 43.8% at KL 6.6. The differences are within the confidence intervals.
- Cost on one A100 80 GB PCIe: PPO 157 s per iteration (PACE), RLOO 90.1 s and Dr. GRPO 89.9 s (ICE). A full critic-free run takes 6.4 h, against 11 h for PPO.
- Peak GPU memory: PPO 57.9 GiB, RLOO and Dr. GRPO 44.3 GiB. RLOO exceeded 44 GiB in its second iteration on an L40S and crashed (`logs/rl-rloo-s1-7514385.out`). Use GPUs with 80 GB.
- Iteration 3 collapsed briefly in 2 of the 3 PPO runs. In `pilot/ppo-s0`, 56% of responses reached EOS and KL rose to 9.5. In `full/ppo-s1`, 48% reached EOS and KL rose to 15.8. Both recovered by iteration 4. `full/ppo-s2` did not collapse. Neither critic-free run collapsed: in iterations 1 to 10, at least 96% of responses reached EOS and KL stayed below 5.1.

## What is missing

- Second seeds of RLOO and Dr. GRPO, and a third PPO seed. These were dropped for time. With one seed per critic-free arm, the comparison above cannot separate an arm effect from seed variance.

To add a seed on a machine with one 80 GB GPU per run:

```bash
bash scripts/download_assets.sh
python -m igpt.rl --config configs/rl/rloo.yaml --seed 2
python -m igpt.evaluate --run runs/rloo-s2 --dtype float32 --num-prompts 256 --no-init
```

Keep `--dtype float32 --num-prompts 256` so the new scores match the scores above. Then copy `config.yaml`, `metrics.jsonl`, `DONE` and `eval/` of each run into `results/full/<run>/` and rerun:

```bash
python -m igpt.analyze results/full --out results/full/analysis
```
