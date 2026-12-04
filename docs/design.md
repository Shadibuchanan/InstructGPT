# Design

This repo reproduces InstructGPT's three stages at 1B scale on TL;DR summarization, then swaps one component of the RL stage and measures the effect. It is built so that the baseline and every modification differ in exactly one place.

## Why the RL stage is our own code

TRL 1.19.0 (Dec 2026) ships `SFTTrainer`, `RewardTrainer`, `DPOTrainer`, `RLOOTrainer` and `GRPOTrainer`. It ships no PPO trainer, not even under `trl.experimental` (checked in the 1.19.0 wheel). Mixing a pinned old TRL for PPO with a new TRL for RLOO would confound the comparison: different generation code, padding, logging and defaults. So stages 1 and 2 use the TRL CLI, and stage 3 is one small loop in `src/igpt/` where the advantage estimator is the only thing that changes between arms.

## Stages and assets

| Stage | How | Default asset (skip training by using it) |
|---|---|---|
| 1. SFT | `trl sft --config configs/sft.yaml` | `trl-lib/pythia-1b-deduped-tldr-sft` |
| 2. Reward model | `trl reward --config configs/reward.yaml` | `trl-lib/pythia-1b-deduped-tldr-rm` (proxy RM) |
| 3. RL | `python -m igpt.rl --config configs/rl/<arm>.yaml` | starts from the SFT checkpoint |
| Gold judge | eval only | `trl-lib/pythia-6.9b-deduped-tldr-rm` |
| Data | | `trl-lib/tldr` (prompt, completion), `trl-lib/tldr-preference` (prompt, chosen, rejected) |

Prompts in `trl-lib/tldr` already end in `\n\nTL;DR:`. Pythia's EOS id is 0.

Huang et al.'s own checkpoints (`vwxyzjn/EleutherAI_pythia-{1b,2.8b,6.9b}-deduped__reward__tldr`) store 4 seeds per size on revision branches such as `reward__44413__1708628552`. They use a custom `ScalarModel` class, so they need a small loader. They are a free RM ensemble for the Rank 3 modification.

## Core data shape

One RL iteration produces a `Rollout`. Every tensor is aligned on the response axis.

| Field | Shape | Meaning |
|---|---|---|
| `query` | `[B, Lq]` | prompt ids, left padded |
| `query_mask` | `[B, Lq]` | 1 on real prompt tokens |
| `response` | `[B, Lr]` | sampled ids, padded after the first EOS |
| `response_mask` | `[B, Lr]` | 1 up to and including the first EOS |
| `logprobs` | `[B, Lr]` | policy log-probs at sampling time |
| `ref_logprobs` | `[B, Lr]` | frozen SFT log-probs |
| `values` | `[B, Lr]` or `None` | critic values, only when the estimator needs a critic |
| `score` | `[B]` | RM score, replaced by `missing_eos_score` when no EOS was generated |
| `group` | `[B]` | prompt index; `k` consecutive rows share a prompt |

Masks are built from the first EOS position, never by comparing to the pad id, because Pythia's pad and EOS can share an id.

## The one swappable axis: an advantage estimator registry

```python
ESTIMATORS: dict[str, Estimator]  # name -> Estimator(needs_critic, compute)
```

All arms optimize the same KL-regularized objective. The per-token reward is `r_t = -kl_coef * (logprob_t - ref_logprob_t)`, with `score` added at the last valid token (KL in the reward, k1 estimator, as in Huang et al.). The sequence return is `R = score - kl_coef * sum_t KL_t`.

| Name | Critic | Advantage | Source |
|---|---|---|---|
| `ppo` | yes | GAE(gamma, lam) on per-token rewards, whitened over valid tokens | Ouyang 2022, Huang 2024 |
| `rloo` | no | `R_i - mean_{j != i} R_j` within the group, broadcast to tokens | Ahmadian 2024 |
| `grpo` | no | `(R_i - mean_g) / (std_g + eps)`, broadcast | Shao 2024 |
| `dr_grpo` | no | `R_i - mean_g`, broadcast | Liu 2025 |
| `reinforce_pp` | no | per-token reward-to-go (gamma=1), whitened over the global batch | Hu 2025 |

`k` applies only to the grouped estimators (`rloo`, `grpo`, `dr_grpo`). `ppo` and `reinforce_pp` always use one sample per prompt.

Because every arm shares one loss, `grpo` here is not the paper's exact algorithm. The paper averages the loss per sequence and puts the KL in the loss. Here every arm uses a token-level mean over the minibatch and the KL in the reward. `dr_grpo` therefore differs from `grpo` only by not dividing by the group std. The length-bias fix that Dr. GRPO is known for is already present in every arm. Say this in the report.

Everything else is shared: the clipped-ratio policy loss, `ppo_epochs`, minibatching, the optimizer, generation settings and the KL coefficient. `ppo` adds the clipped value loss (`vf_coef`, `cliprange_value`). Adding an arm is one registry entry and one YAML file.

Fairness rule: every arm generates the same number of samples per iteration (`rollout_batch_size`). Group methods use `rollout_batch_size / k` prompts with `k` samples each. PPO uses `k = 1`.

## Model plumbing

- Policy and reference are `AutoModelForCausalLM`. Log-probs come from `logits / temperature` (Huang detail) on `concat(query, response)`, with `position_ids = cumsum(mask) - 1` for left padding.
- The RM and critic are `AutoModelForSequenceClassification`. One helper runs the backbone and the `score` head to get a scalar per token. The RM reads it at the last valid token. The critic reads every response position. The critic is initialized from the RM (Huang detail).
- Dropout is off everywhere. Weights and optimizer state stay in fp32, and forward passes run under bf16 autocast (`dtype`). The LM head and the score head run in fp32. With bf16 weights, most Adam updates at `lr 3e-6` would round away. The reference model and RM use the same numerics as the policy, so the KL is about 0 at the first iteration.
- Training uses gradient checkpointing on a single GPU. Full fine-tuning of a 1B policy plus critic needs about 40 GB by estimate, which fits in 80 GB. A 32 GB V100 needs a smaller model.
- The optimizer is AdamW with `adam_eps 1e-5`, no weight decay and no gradient clipping (`max_grad_norm 0`). The learning rate decays linearly to 0 and is computed from the iteration number, so it has no state to save.

### Known risk: bf16 noise in the PPO ratio

On CPU, a random weight step of ±3e-6 on the 1B SFT model changed `approxkl` by 3.9e-7 in fp32 but by 1.4e-3 under bf16. bf16 against fp32 with no step at all differs by 2.4e-3. Under bf16, the ratio and `clipfrac` can therefore partly measure rounding noise. CUDA autocast differs from CPU autocast, so the pilot measures this on the A100 (see [experiment-plan.md](experiment-plan.md)).

## Defaults (Huang et al. 1B, shortened)

`lr 3e-6`, `rollout_batch_size 512`, `num_mini_batches 4`, `ppo_epochs 4`, `cliprange 0.2`, `vf_coef 0.1`, `cliprange_value 0.2`, `gamma 1.0`, `lam 0.95`, `kl_coef 0.05`, `temperature 0.7`, `max_new_tokens 53`, `missing_eos_score -1.0`, `k 4` for group methods. `total_episodes 131072` (256 iterations) instead of 1M, to fit the cluster budget.

## Runs, checkpoints and resumption

A run directory is `runs/<arm>-s<seed>/`. It holds these files:

- `config.yaml` has the resolved config, the git commit and the torch, transformers and trl versions.
- `metrics.jsonl` has one row per iteration.
- `ckpt-<iteration>/` is written every `save_every` iterations (default 32, so 8 per run). It holds the policy alone, in the autocast dtype, for evaluation. `igpt.evaluate --prune` deletes each one after scoring it, except the last.
- `latest/` is written only on `SIGUSR1`, or at the end when `keep_latest` is true. With optimizer state it takes 12 GB for a critic-free arm and 24 GB for PPO, and a save briefly holds two copies, so saving it every `save_every` iterations would let a few concurrent runs fill the 300 GB scratch quota. It holds the fp32 policy, the critic, the optimizer state, the iteration and the RNG state. The loop writes it to a temporary directory and renames it into place, so a crash during a save leaves a usable copy. A finished run deletes it unless `keep_latest` is true.
- `DONE` marks a finished run.

Starting a run whose `latest/` exists resumes it. A resumed run reproduces an uninterrupted run exactly on CPU. Starting a run that has `DONE` exits at once. Resubmitting the same job is therefore always safe. The loop checks for `SIGUSR1` between iterations, so one iteration must finish within Slurm's 300-second warning. A hard kill without the warning, such as a node failure, loses the run back to its last `SIGUSR1` save, or to the start. On an A100 80 GB the pilot measured 157 s per PPO iteration and 90 s per RLOO iteration, so a 256-iteration run takes about 11 or 6.4 hours and fits in one 16-hour job.

## Evaluation

`python -m igpt.evaluate --run runs/<arm>-s<seed>` evaluates the starting SFT policy as iteration 0 and then each `ckpt-*`. It uses a fixed set of validation prompts (default 512, sampled at temperature 0.7 with a fixed seed). Each checkpoint gets its own `eval/iter-NNNNNN.jsonl`, and a rerun skips finished files. It writes one JSONL row per sample:

- the proxy RM score and the gold RM score;
- the gold score of the human reference summary, and whether the policy beats it;
- the sequence KL to the SFT model and the response length.

`python -m igpt.analyze runs/` aggregates over seeds. It produces a table with two-level bootstrap CIs (resample seeds, then prompts) and a gold-score-vs-KL plot, which gives the Gao-style overoptimization view per arm.
