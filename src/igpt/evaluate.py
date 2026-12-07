"""python -m igpt.evaluate --run runs/<arm>-s<seed>

Scores every ckpt-* of a run (plus the starting policy as iteration 0) on a fixed set of validation prompts and
writes one JSONL row per sample to <run>/eval/iter-<iteration>.jsonl. Finished checkpoints are skipped.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch

from igpt.config import read_run_config
from igpt.models import (
    DTYPES, autocast, check_same_tokenizer, load_policy, load_scalar_model, load_tokenizer, response_logprobs,
    sequence_scores,
)
from igpt.rollout import eos_mask, generate


def checkpoints(run_dir: Path, include_init: bool, init_model: str) -> list[tuple[int, str]]:
    found = []
    for path in run_dir.glob("ckpt-*"):
        match = re.fullmatch(r"ckpt-(\d+)", path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), str(path)))
    if include_init:
        found.append((0, init_model))
    return sorted(found)


def right_padded(tok, texts: list[str], length: int, device: str) -> torch.Tensor:
    ids = [tok(t, add_special_tokens=False).input_ids[: length - 1] + [tok.eos_token_id] for t in texts]
    out = torch.full((len(ids), length), tok.pad_token_id, dtype=torch.long)
    for i, row in enumerate(ids):
        out[i, : len(row)] = torch.tensor(row)
    return out.to(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m igpt.evaluate")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--num-prompts", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-reference-tokens", type=int, default=128)
    parser.add_argument("--gold-reward-model", help="defaults to the run's gold_reward_model")
    parser.add_argument("--device", help="defaults to the run's device")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"],
                        help="defaults to the run's dtype; use float32 on CPUs without bf16 support")
    parser.add_argument("--no-init", action="store_true", help="skip iteration 0 (the starting policy)")
    parser.add_argument("--prune", action="store_true",
                        help="on a DONE run, delete each evaluated ckpt-* except the last one")
    args = parser.parse_args(argv)

    from datasets import load_dataset

    cfg = read_run_config(args.run)
    device = args.device or cfg.device
    dtype = args.dtype or cfg.dtype
    gold_name = args.gold_reward_model or cfg.gold_reward_model
    final = max((it for it, _ in checkpoints(args.run, False, "")), default=0)
    todo = [
        (it, src) for it, src in checkpoints(args.run, not args.no_init, cfg.policy_model)
        if not (args.run / "eval" / f"iter-{it:06d}.jsonl").exists()
    ]
    if not todo:
        print(f"{args.run}: every checkpoint already evaluated", flush=True)
        return 0

    data = load_dataset(cfg.dataset, split=cfg.eval_split)
    gen = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(data), generator=gen)[: args.num_prompts].tolist()
    prompts = [data[i]["prompt"] for i in indices]
    references = [data[i]["completion"] for i in indices]

    torch.manual_seed(args.seed)
    tok = load_tokenizer(cfg.policy_model)
    check_same_tokenizer(tok, cfg.reward_model)
    check_same_tokenizer(tok, gold_name)
    ref = load_policy(cfg.policy_model, device, trainable=False)
    proxy = load_scalar_model(cfg.reward_model, device, trainable=False)
    gold = load_scalar_model(gold_name, device, trainable=False, dtype=DTYPES[dtype])

    batches = []
    for start in range(0, len(prompts), args.batch_size):
        enc = tok(prompts[start:start + args.batch_size], padding=True, truncation=True,
                  max_length=cfg.max_prompt_length, return_tensors="pt")
        batches.append((start, enc.input_ids.to(device), enc.attention_mask.to(device)))

    ref_gold = []
    with torch.no_grad(), autocast(device, dtype):
        for start, query, query_mask in batches:
            response = right_padded(tok, references[start:start + len(query)], args.max_reference_tokens, device)
            mask, _ = eos_mask(response, tok.eos_token_id)
            ref_gold.append(sequence_scores(gold, query, query_mask, response, mask))
    ref_gold = torch.cat(ref_gold).tolist()

    out_dir = args.run / "eval"
    out_dir.mkdir(exist_ok=True)
    for iteration, src in todo:
        policy = load_policy(src, device, trainable=False)
        torch.manual_seed(args.seed)
        rows = []
        with torch.no_grad(), autocast(device, dtype):
            for start, query, query_mask in batches:
                response, mask, has_eos = generate(
                    policy, query, query_mask, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id,
                    temperature=cfg.temperature, max_new_tokens=cfg.max_new_tokens,
                )
                batch = (query, query_mask, response, mask)
                logp = response_logprobs(policy, *batch, cfg.temperature)
                ref_logp = response_logprobs(ref, *batch, cfg.temperature)
                kl = ((logp - ref_logp) * mask).sum(1)
                proxy_score = sequence_scores(proxy, *batch)
                gold_score = sequence_scores(gold, *batch)
                for j in range(query.shape[0]):
                    i = start + j
                    length = int(mask[j].sum())
                    rows.append({
                        "run": args.run.name, "arm": cfg.name, "seed": cfg.seed, "iteration": iteration,
                        "prompt_index": indices[i],
                        "proxy_score": proxy_score[j].item(),
                        "gold_score": gold_score[j].item(),
                        "ref_gold_score": ref_gold[i],
                        "beats_reference": bool(gold_score[j].item() > ref_gold[i]),
                        "kl": kl[j].item(),
                        "length": length,
                        "has_eos": bool(has_eos[j]),
                        "response": tok.decode(response[j, :length], skip_special_tokens=True),
                    })
        tmp = out_dir / f"iter-{iteration:06d}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
        tmp.replace(out_dir / f"iter-{iteration:06d}.jsonl")
        gold_mean = sum(r["gold_score"] for r in rows) / len(rows)
        win = sum(r["beats_reference"] for r in rows) / len(rows)
        kl_mean = sum(r["kl"] for r in rows) / len(rows)
        print(f"{args.run.name} iteration {iteration}: gold {gold_mean:.3f} win {win:.3f} kl {kl_mean:.3f}",
              flush=True)
        del policy
        if args.prune and iteration and iteration != final and (args.run / "DONE").exists():
            shutil.rmtree(src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
