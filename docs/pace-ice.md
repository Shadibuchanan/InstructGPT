# How to run experiments on PACE-ICE

This guide takes you from a fresh PACE-ICE account to a running RL sweep. The limits in step 2 were measured on the cluster on 2026-12-02 for user `sbuchanan38`. Check them again if you use another account or a later term.

## 1. Connect

1. Connect to the GT VPN (GlobalProtect).
2. Log in with your GT username:

	```bash
	ssh <gt-username>@login-ice.pace.gatech.edu
	```


## 2. Verify the limits

The `#SBATCH` lines in `slurm/*.sbatch` use the values in the "Measured" column.

| What | Command | Measured on 2026-12-02 |
|---|---|---|
| Account and QOS | `sacctmgr show assoc user=$USER format=account,qos` | account `coc`, QOS `coc-ice` |
| GPU partitions | `scontrol show partition <name>` | `coc-gpu` (A100 80 GB, A40, L40S, MI210, RTX 6000, V100), priority tier 10. `ice-gpu` (adds H100 and H200), tier 2, and its jobs can be requeued for higher tiers. `ice-bw-gpu` (RTX Pro 6000 Blackwell), tier 2. `coe-gpu` needs a College of Engineering QOS. |
| Max walltime | same | 16 h on `coc-gpu` and `ice-gpu`. The `coc-ice` QOS sets no limit of its own. |
| GPU-hour caps | `sacctmgr show assoc user=$USER format=grptresmins,maxtresmins` | none at the QOS or account level |
| GRES strings | `sinfo -o "%P %G"` | lowercase, for example `gpu:a100:1`. Node features such as `A100-80GB` select a model with `--gres=gpu:1 --constraint=A100-80GB`. |
| Home and scratch quotas | `pace-quota` | scratch 300 GB and 1,000,000 files |
| Scratch path | `ls -la ~/scratch` | `~/scratch` links to `/storage/ice1/8/4/sbuchanan38` |
| `uv` module | `module avail uv` | `uv/0.9.17` (default) |

Two measurements affect planning:

- Scratch was 97% full (291 of 300 GB), with 91% of the file quota used. The setup needs about 35 GB for models and about 8 GB for the environment. Each 1B `latest/` checkpoint with optimizer state is about 16 GB. Free about 100 GB before you run `scripts/pace_setup.sh`.
- On 2026-12-03 every H100, H200 and A100 was allocated, and this account's fairshare was 0.005 after heavy past usage. Partition tier outranks fairshare, so the sbatch scripts use `coc-gpu` on A100 80 GB. One GPU model also keeps wall-clock comparisons between arms fair. Each run records its GPU in `config.yaml`. Expect queue waits of hours. `sbatch --test-only` prints Slurm's worst-case start estimate for a job before you submit it.

If the QOS or GRES string changes, edit the `#SBATCH` lines in `slurm/rl.sbatch`, `slurm/eval.sbatch` and `slurm/trl.sbatch`. If the scratch path changes, set `SCRATCH_DIR` in `slurm/env.sh`.

## 3. Install

Keep the code in home and everything large in scratch. Home is small, and a 1B checkpoint with optimizer state is about 16 GB.

```bash
git clone <repo-url> ~/InstructGPT
cd ~/InstructGPT
bash scripts/pace_setup.sh
```

`scripts/pace_setup.sh` creates the environment at `~/scratch/igpt-venv` with `uv sync`, then runs `scripts/download_assets.sh`. That script downloads the SFT model, the proxy RM, the 6.9B gold RM and both TL;DR datasets into `~/scratch/hf_cache`, about 35 GB in total. You can rerun either script safely.

## 4. Check internet on a compute node

The sbatch scripts set `HF_HUB_OFFLINE=1`, so jobs read only the cache from step 3. To learn whether compute nodes can reach the Hub, run this once:

```bash
srun -p coc-gpu --qos=coc-ice --gres=gpu:1 --time=00:05:00 curl -sI https://huggingface.co | head -1
```

If it prints `HTTP/2 200`, you can drop `HF_HUB_OFFLINE` from `slurm/env.sh`. Keep it if you want runs to fail loudly on a missing asset instead of downloading in the middle of a job.

## 5. Run the smoke test on a GPU

Before you submit an 8-hour job, run the tiny config interactively. It takes a few minutes and catches CUDA, bf16 and path problems.

```bash
salloc -p coc-gpu --qos=coc-ice --gres=gpu:1 --constraint=A100-80GB --cpus-per-task=8 --mem=32G --time=00:30:00
source slurm/env.sh
"$PY" -m igpt.rl --config configs/rl/smoke.yaml device=cuda
"$PY" -m pytest -q
exit
```

## 6. Run a pilot to measure cost

Run one short PPO job and one short RLOO job. Use the numbers to fill in the budget in [experiment-plan.md](experiment-plan.md).

```bash
sbatch slurm/rl.sbatch ppo 0 total_episodes=8192 save_every=4
sbatch slurm/rl.sbatch rloo 0 total_episodes=8192 save_every=4
```

When they finish, read the iteration time and peak memory from `runs/<arm>-s0/metrics.jsonl`. Then run `sacct -j <jobid> --format=elapsed,maxrss`.

## 7. Submit the sweep

```bash
bash slurm/sweep.sh "ppo rloo dr_grpo" "1 2 3"
squeue -u $USER
tail -f logs/rl-rloo-s1-*.out
```

Each job runs until 5 minutes before its walltime. Then Slurm sends `SIGUSR1`. The training loop saves `latest/` and exits, and the job resubmits itself. A resubmitted job resumes from `latest/`. A finished run writes `DONE`, and later submissions of it exit at once. You can resubmit any job safely.

## 8. Evaluate and analyze

```bash
for arm in ppo rloo dr_grpo; do for s in 1 2 3; do sbatch slurm/eval.sbatch $arm $s; done; done
"$PY" -m igpt.analyze runs/
```

## 9. Keep your results

Scratch is wiped at the end of the semester.

- To upload W&B logs, run `wandb sync ~/scratch/wandb/offline-run-*` from a login node.
- To keep the eval outputs and analysis, copy them off the cluster:

	```bash
	rsync -av --exclude 'ckpt-*' --exclude latest <gt-username>@login-ice.pace.gatech.edu:~/scratch/igpt-runs/ ./runs/
	```

`slurm/eval.sbatch` already deletes every scored checkpoint except the last one of each run.
