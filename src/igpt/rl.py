"""python -m igpt.rl --config configs/rl/<arm>.yaml [--seed N] [key=value ...]"""

import argparse
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import torch

from igpt.advantages import ESTIMATORS, masked_mean, sequence_returns
from igpt.config import Config, dump_config, load_config
from igpt.models import (
    autocast, check_same_tokenizer, load_policy, load_scalar_model, load_tokenizer, response_logprobs,
    response_values,
)
from igpt.rollout import collect, prompt_indices

_stop_requested = False


def _request_stop(signum, frame):
    global _stop_requested
    _stop_requested = True
    print(f"signal {signum}: will save latest/ and exit after this iteration", flush=True)


def _replace_dir(tmp: Path, dst: Path) -> None:
    old = dst.with_name(dst.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if dst.exists():
        dst.rename(old)
    tmp.rename(dst)
    shutil.rmtree(old, ignore_errors=True)


def _recover_latest(run_dir: Path) -> Path | None:
    """latest/ is swapped in by rename, so a crash leaves either latest/ or latest.old/ complete."""
    latest, old = run_dir / "latest", run_dir / "latest.old"
    shutil.rmtree(run_dir / "latest.tmp", ignore_errors=True)
    if not latest.exists() and old.exists():
        old.rename(latest)
    return latest if (latest / "state.pt").exists() else None


def _rng_state() -> dict:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_latest(run_dir: Path, iteration: int, policy, critic, tok, optimizer) -> None:
    tmp = run_dir / "latest.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    policy.save_pretrained(tmp / "policy")
    tok.save_pretrained(tmp / "policy")
    if critic is not None:
        critic.save_pretrained(tmp / "critic")
    torch.save(
        {"iteration": iteration, "optimizer": optimizer.state_dict(), "rng": _rng_state()}, tmp / "state.pt"
    )
    _replace_dir(tmp, run_dir / "latest")


def save_checkpoint(run_dir: Path, iteration: int, policy, tok, dtype: torch.dtype) -> None:
    tmp = run_dir / f"ckpt-{iteration}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    policy.save_pretrained(tmp, state_dict={k: v.to(dtype) for k, v in policy.state_dict().items()})
    tok.save_pretrained(tmp)
    _replace_dir(tmp, run_dir / f"ckpt-{iteration}")


def _truncate_metrics(path: Path, iteration: int) -> None:
    if not path.exists():
        return
    rows = [line for line in path.read_text().splitlines() if line.strip()]
    kept = [line for line in rows if json.loads(line)["iteration"] <= iteration]
    path.write_text("".join(line + "\n" for line in kept))


def _validate(cfg: Config) -> int:
    if cfg.advantage not in ESTIMATORS:
        raise ValueError(f"advantage must be one of {sorted(ESTIMATORS)}, got {cfg.advantage!r}")
    k = cfg.k if ESTIMATORS[cfg.advantage].grouped else 1
    if ESTIMATORS[cfg.advantage].grouped and k < 2:
        raise ValueError(f"{cfg.advantage} needs k >= 2")
    if cfg.rollout_batch_size % k or cfg.rollout_batch_size % cfg.num_mini_batches:
        raise ValueError("rollout_batch_size must be divisible by k and by num_mini_batches")
    if cfg.num_iterations < 1:
        raise ValueError("total_episodes must be at least rollout_batch_size")
    return k


def train_step(policy, critic, optimizer, rollout, advantages, returns, cfg) -> dict:
    policy.train()
    if critic is not None:
        critic.train()
    batch = rollout.response.shape[0]
    mb_size = batch // cfg.num_mini_batches
    sums: dict[str, float] = {}
    total_tokens = 0.0
    params = [p for group in optimizer.param_groups for p in group["params"]]
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(batch, device=rollout.response.device)
        for start in range(0, batch, mb_size):
            mb = perm[start:start + mb_size]
            n_tokens = rollout.response_mask[mb].sum().float()
            optimizer.zero_grad(set_to_none=True)
            for micro in mb.split(cfg.train_micro_batch_size):
                r = rollout.rows(micro)
                adv, mask = advantages[micro], r.response_mask.float()
                args = (r.query, r.query_mask, r.response, r.response_mask)
                with autocast(cfg.device, cfg.dtype):
                    new_logp, entropy = response_logprobs(policy, *args, cfg.temperature, with_entropy=True)
                    vpred = response_values(critic, *args) if critic is not None else None
                log_ratio = (new_logp - r.logprobs) * mask
                ratio = log_ratio.exp()
                pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.cliprange, 1 + cfg.cliprange))
                loss = (pg * mask).sum() / n_tokens
                stats = {
                    "pg_loss": pg, "entropy": entropy, "approxkl": 0.5 * log_ratio ** 2,
                    "clipfrac": ((ratio - 1).abs() > cfg.cliprange).float(), "ratio": ratio,
                }
                if vpred is not None:
                    ret = returns[micro]
                    old_v = r.values
                    v_clipped = old_v + (vpred - old_v).clamp(-cfg.cliprange_value, cfg.cliprange_value)
                    vf = 0.5 * torch.max((vpred - ret) ** 2, (v_clipped - ret) ** 2)
                    loss = loss + cfg.vf_coef * (vf * mask).sum() / n_tokens
                    stats["vf_loss"] = vf
                    stats["vf_clipfrac"] = ((vpred - old_v).abs() > cfg.cliprange_value).float()
                loss.backward()
                for key, value in stats.items():
                    sums[key] = sums.get(key, 0.0) + float((value.detach() * mask).sum())
                total_tokens += float(mask.sum())
            if cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
    policy.eval()
    if critic is not None:
        critic.eval()
    return {key: value / total_tokens for key, value in sums.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m igpt.rl")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides, args.seed)
    k = _validate(cfg)
    run_dir = cfg.run_dir
    if (run_dir / "DONE").exists():
        print(f"{run_dir} is already DONE; nothing to do", flush=True)
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _request_stop)

    from datasets import load_dataset

    torch.manual_seed(cfg.seed)
    estimator = ESTIMATORS[cfg.advantage]
    prompts = load_dataset(cfg.dataset, split=cfg.train_split)["prompt"]
    if cfg.max_train_prompts:
        prompts = prompts[: cfg.max_train_prompts]
    tok = load_tokenizer(cfg.policy_model)
    check_same_tokenizer(tok, cfg.reward_model)

    latest = _recover_latest(run_dir)
    policy_src = latest / "policy" if latest else cfg.policy_model
    critic_src = latest / "critic" if latest else cfg.critic_model
    policy = load_policy(str(policy_src), cfg.device, trainable=True,
                         gradient_checkpointing=cfg.gradient_checkpointing)
    ref = load_policy(cfg.policy_model, cfg.device, trainable=False)
    rm = load_scalar_model(cfg.reward_model, cfg.device, trainable=False)
    critic = None
    params = list(policy.parameters())
    if estimator.needs_critic:
        critic = load_scalar_model(str(critic_src), cfg.device, trainable=True,
                                   gradient_checkpointing=cfg.gradient_checkpointing)
        params += list(critic.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, eps=cfg.adam_eps, weight_decay=0.0)

    start = 0
    if latest:
        state = torch.load(latest / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        _set_rng_state(state["rng"])
        start = state["iteration"]
        print(f"resumed {run_dir} from latest/ at iteration {start}", flush=True)
    metrics_path = run_dir / "metrics.jsonl"
    _truncate_metrics(metrics_path, start)

    wandb_run = None
    if cfg.wandb:
        import dataclasses

        import wandb

        wandb_run = wandb.init(project=cfg.wandb_project, name=run_dir.name, id=f"{cfg.name}-s{cfg.seed}",
                               resume="allow", config=dataclasses.asdict(cfg), dir=str(run_dir))

    prompts_per_iter = cfg.rollout_batch_size // k
    ckpt_dtype = torch.float32 if cfg.dtype == "float32" else torch.bfloat16
    last_saved = start
    for it in range(start, cfg.num_iterations):
        t0 = time.time()
        lr_now = cfg.lr * (1.0 - it / cfg.num_iterations)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        idx = prompt_indices(it, prompts_per_iter, len(prompts), cfg.seed)
        enc = tok([prompts[i] for i in idx], padding=True, truncation=True, max_length=cfg.max_prompt_length,
                  return_tensors="pt")
        query = enc.input_ids.repeat_interleave(k, 0).to(cfg.device)
        query_mask = enc.attention_mask.repeat_interleave(k, 0).to(cfg.device)
        group_ids = torch.arange(prompts_per_iter, device=cfg.device).repeat_interleave(k)
        rollout, raw_score, has_eos = collect(policy, ref, rm, critic, query, query_mask, group_ids, cfg,
                                              eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)
        advantages, returns = estimator.compute(rollout, cfg)
        t1 = time.time()
        stats = train_step(policy, critic, optimizer, rollout, advantages, returns, cfg)
        t2 = time.time()

        done = it + 1
        mask = rollout.response_mask.float()
        kl = ((rollout.logprobs - rollout.ref_logprobs) * mask).sum(1)
        row = {
            "iteration": done,
            "episodes": done * cfg.rollout_batch_size,
            "lr": lr_now,
            "score": rollout.score.mean().item(),
            "raw_score": raw_score.mean().item(),
            "eos_frac": has_eos.float().mean().item(),
            "kl": kl.mean().item(),
            "return": sequence_returns(rollout, cfg.kl_coef).mean().item(),
            "response_length": mask.sum(1).mean().item(),
            "adv_mean": masked_mean(advantages, mask).item(),
            "adv_abs_mean": masked_mean(advantages.abs(), mask).item(),
            **stats,
            "time_rollout": t1 - t0,
            "time_update": t2 - t1,
        }
        if rollout.values is not None:
            row["value_mean"] = masked_mean(rollout.values, mask).item()
        if torch.cuda.is_available():
            row["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
        bad =[key for key, value in row.items() if isinstance(value, float) and not math.isfinite(value)]
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if wandb_run is not None:
            wandb_run.log(row, step=done)
        print(" ".join(f"{key}={v:.4g}" if isinstance(v, float) else f"{key}={v}" for key, v in row.items()), flush=True)
        if bad:
            raise FloatingPointError(f"non-finite metrics at iteration {done}: {bad}")

        final = done == cfg.num_iterations
        if done % cfg.save_every == 0 or final:
            save_checkpoint(run_dir, done, policy, tok, ckpt_dtype)
            save_latest(run_dir, done, policy, critic, tok, optimizer)
            last_saved = done
        if _stop_requested and not final:
            if last_saved != done:
                save_latest(run_dir, done, policy, critic, tok, optimizer)
            print(f"stopped at iteration {done} on signal; latest/ saved", flush=True)
            if wandb_run is not None:
                wandb_run.finish()
            return 0

    (run_dir / "DONE").touch()
    if not cfg.keep_latest:
        shutil.rmtree(run_dir / "latest", ignore_errors=True)
    print(f"{run_dir} DONE after {cfg.num_iterations} iterations", flush=True)
    if wandb_run is not None:
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
