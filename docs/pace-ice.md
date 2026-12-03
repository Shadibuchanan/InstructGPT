# How to run experiments on PACE-ICE

This guide takes you from a fresh PACE-ICE account to a running RL sweep. Every cluster limit in it comes from dated or secondary sources, because the current PACE docs sit behind GT SSO. Step 2 tells you how to check each one before you spend GPU hours.

## 1. Connect

1. Connect to the GT VPN (GlobalProtect).
2. Log in with your GT username:

	```bash
	ssh <gt-username>@login-ice.pace.gatech.edu
	```

If the hostname fails, look it up on the PACE ICE page (https://pace.gatech.edu/ice-cluster) or in Open OnDemand.

## 2. Verify the limits

Run these on a login node and write the answers into the table. The defaults in `slurm/*.sbatch` assume the values in the "Assumed" column.

| What | Command | Assumed | Actual |
|---|---|---|---|
| Your QOS (account) | `sacctmgr show assoc user=$USER format=account,qos` | `coc-ice` | |
| Max walltime | `sacctmgr show qos format=name,maxwall` | 8 h | |
| GPU-hour or GPU-per-job caps | `sacctmgr show qos format=name,maxtrespu,maxtrespj,grptresmins` | 16 GPU-h per student (2023 source) | |
| GPU types and GRES strings | `sinfo -o "%P %G %N"` | `gpu:H100:1`, `gpu:H200:1` | |
| Home and scratch quotas | `pace-quota` | 15 GB home, 100 to 300 GB scratch | |
| Scratch path | `ls -la ~/scratch` | `~/scratch` | |
| `uv` module | `module avail uv` | present | |

If the QOS or GRES string differs, edit the `#SBATCH` lines in `slurm/rl.sbatch`, `slurm/eval.sbatch` and `slurm/trl.sbatch`. If the scratch path differs, set `SCRATCH_DIR` in `slurm/env.sh`.

If the GPU-hour cap is real and cumulative, read the budget section of [experiment-plan.md](experiment-plan.md) before you submit anything, and ask the instructor about a course allocation.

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
srun --qos=coc-ice --gres=gpu:H100:1 --time=00:05:00 curl -sI https://huggingface.co | head -1
```

If it prints `HTTP/2 200`, you can drop `HF_HUB_OFFLINE` from `slurm/env.sh`. Keep it if you want runs to fail loudly on a missing asset instead of downloading in the middle of a job.

## 5. Run the smoke test on a GPU

Before you submit an 8-hour job, run the tiny config interactively. It takes a few minutes and catches CUDA, bf16 and path problems.

```bash
salloc --qos=coc-ice --gres=gpu:H100:1 --cpus-per-task=8 --mem=32G --time=00:30:00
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

Keep only the checkpoints you plan to cite. Each one is several GB.
