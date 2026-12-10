# InstructGPT at 1B, with and without the critic

This repo reproduces the three stages of InstructGPT (Ouyang et al. 2022) on TL;DR summarization with Pythia-1B: supervised fine-tuning, a reward model, and PPO. It then replaces PPO's advantage estimator with critic-free alternatives (RLOO, GRPO, Dr. GRPO, REINFORCE++) and compares them with PPO on gold reward at matched KL.

The research behind the choice of modification is in [docs/research/report.md](docs/research/report.md). The plan is in [docs/experiment-plan.md](docs/experiment-plan.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/igpt/` | The RL loop, the advantage estimators, evaluation and analysis |
| `configs/` | TRL CLI configs for SFT, RM and DPO. `configs/rl/` has one YAML per RL arm. |
| `slurm/` | PACE-ICE job scripts. They checkpoint before the walltime and resubmit themselves. |
| `scripts/` | Cluster setup and asset download |
| `tests/` | Estimator tests and a CPU smoke test |
| `docs/` | Design, experiment plan, PACE-ICE guide, research report and notes |
| `results/` | Metrics, gold-RM scoring and analysis of every finished run. [results/README.md](results/README.md) lists what is done and what is missing. |

## Install

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url> && cd InstructGPT
uv sync --extra dev
```

`uv sync` installs the dependencies pinned in `pyproject.toml`: PyTorch 2.6 or later, Transformers, TRL 1.19.0, Datasets and Accelerate. A GPU with 80 GB of memory runs the 1B experiments. A CPU is enough for the tests and the smoke config.

To set up PACE-ICE, follow [docs/pace-ice.md](docs/pace-ice.md).

## Run

Run the tests and a two-iteration RL run on CPU:

```bash
uv run pytest
uv run python -m igpt.rl --config configs/rl/smoke.yaml
```

Run one RL arm. By default it starts from the public `trl-lib/pythia-1b-deduped-tldr-sft` and `trl-lib/pythia-1b-deduped-tldr-rm` checkpoints:

```bash
uv run python -m igpt.rl --config configs/rl/rloo.yaml --seed 1
uv run python -m igpt.evaluate --run runs/rloo-s1
uv run python -m igpt.analyze runs/
```

To override any config value, append `key=value` to the command, for example `kl_coef=0.1 total_episodes=32768`.

To train your own SFT model and reward model instead of using the public ones, run:

```bash
uv run trl sft --config configs/sft.yaml
uv run trl reward --config configs/reward.yaml
```

Then point `policy_model` and `reward_model` in `configs/rl/base.yaml` at the output directories.

## Reproduce the results

- Each run writes its resolved config, the git commit, the seed and the package versions to `runs/<arm>-s<seed>/config.yaml`.
- Every arm reads the same SFT model, proxy RM, gold RM and datasets. `scripts/download_assets.sh` lists them.
- `igpt.evaluate` saves every generation to JSONL, so you can judge again without generating again.
- GPU sampling is not bitwise deterministic. The analysis therefore uses 3 seeds per arm and bootstrap confidence intervals.

## References

- Ouyang et al. 2022. Training language models to follow instructions with human feedback. arXiv:2203.02155.
- Huang et al. 2024. The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization. arXiv:2403.17031.
- Ahmadian et al. 2024. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. arXiv:2402.14740.
- Gao et al. 2023. Scaling Laws for Reward Model Overoptimization. arXiv:2210.10760.

The research report has the full reference list.
