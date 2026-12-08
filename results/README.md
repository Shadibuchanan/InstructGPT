# Results

These are the outputs of every finished run, copied from PACE-ICE on 2026-12-08. Checkpoints are not included, since each one is 1.9 GB.

| Folder | Contents |
|---|---|
| `full/` | Full-length runs: 256 iterations, 131,072 episodes. PPO seeds 1 and 2. |
| `pilot/` | Pilot runs: 16 iterations, 8,192 episodes, seed 0. One PPO and one RLOO run at matched samples. |
| `<run>/config.yaml` | The resolved config, with provenance (git commit, GPU, torch, transformers and trl versions). |
| `<run>/metrics.jsonl` | One row per training iteration, scored by the proxy RM the policy trains against. |
| `<run>/eval/iter-*.jsonl` | Gold-RM scoring of each checkpoint on 256 test prompts. Each row holds one prompt's response, its gold and proxy scores, its KL to the SFT policy, and whether it beats the human reference summary. |
| `*/analysis/` | Output of `python -m igpt.analyze`: `table.md`, `summary.csv` (every checkpoint) and `gold_vs_kl.png`. |
| `logs/` | Slurm logs of every job, including the failed ones. |

## How the scoring was run

Every `eval/` file was produced on PACE CPU nodes with:

```bash
python -m igpt.evaluate --run <run> --device cpu --dtype float32 --num-prompts 256
```

The prompts are the first 256 of a fixed permutation (seed 0) of the TL;DR test split, so every checkpoint of every run is scored on the same prompts. Iteration 0 is the SFT policy, which all arms share. It is scored once, in `full/ppo-s1` and `pilot/ppo-s0`.

## Findings so far

- PPO, 2 seeds: gold score 4.31 → 7.58 and win rate against the reference 20% → 81% at KL 23.5. The gold score levels off after about iteration 128. Seeds agree within the confidence intervals.
- Pilot at 8,192 samples, 1 seed each: RLOO reaches gold 5.87, win rate 44.5% at KL 5.8. PPO reaches gold 5.79, win rate 43.8% at KL 6.6. The differences are within the confidence intervals.
- Cost on one A100 80 GB: PPO 157 s per iteration, RLOO 90 s.
- Peak GPU memory: PPO 57.9 GiB. RLOO exceeded 44 GiB in its second iteration on an L40S and crashed (`logs/rl-rloo-s1-7514385.out`). Use GPUs with 80 GB.
- Iteration 3 collapsed briefly in 2 of the 3 PPO runs. In `pilot/ppo-s0`, 56% of responses reached EOS and KL rose to 9.5. In `full/ppo-s1`, 48% reached EOS and KL rose to 15.8. Both recovered by iteration 4. `full/ppo-s2` did not collapse.

## What is missing

Full-length runs of RLOO and Dr. GRPO, at least seed 1 of each. To finish on another machine with one 80 GB GPU per run:

```bash
bash scripts/download_assets.sh
python -m igpt.rl --config configs/rl/rloo.yaml --seed 1
python -m igpt.rl --config configs/rl/dr_grpo.yaml --seed 1
python -m igpt.evaluate --run runs/rloo-s1 --dtype float32 --num-prompts 256 --no-init
python -m igpt.evaluate --run runs/dr_grpo-s1 --dtype float32 --num-prompts 256 --no-init
```

Keep `--dtype float32 --num-prompts 256` so the new scores match the PPO scores above. Then copy `config.yaml`, `metrics.jsonl` and `eval/` of each run into `results/full/<run>/` and rerun:

```bash
python -m igpt.analyze results/full --out results/full/analysis
```
