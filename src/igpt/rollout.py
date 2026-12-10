import dataclasses
from dataclasses import dataclass

import torch
from transformers import GenerationConfig

from igpt.models import autocast, response_logprobs, response_values, sequence_scores


@dataclass
class Rollout:
    query: torch.Tensor
    query_mask: torch.Tensor
    response: torch.Tensor
    response_mask: torch.Tensor
    logprobs: torch.Tensor
    ref_logprobs: torch.Tensor
    values: torch.Tensor | None
    score: torch.Tensor
    group: torch.Tensor

    def rows(self, idx: torch.Tensor) -> "Rollout":
        return Rollout(**{
            f.name: None if getattr(self, f.name) is None else getattr(self, f.name)[idx]
            for f in dataclasses.fields(self)
        })


def eos_mask(response: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask that is 1 up to and including the first EOS, and whether each row has an EOS.

    Built from the first EOS position, never by comparing to the pad id, since pad and EOS may share an id.
    """
    is_eos = response == eos_id
    has_eos = is_eos.any(1)
    seen_before = (is_eos.cumsum(1) - is_eos.long()) > 0
    return (~seen_before).long(), has_eos


def generate(policy, query, query_mask, *, eos_id: int, pad_id: int, temperature: float, max_new_tokens: int):
    """Sample responses, right padded to max_new_tokens with pad_id after the first EOS."""
    gen = GenerationConfig(
        do_sample=True, temperature=temperature, top_k=0, top_p=1.0, max_new_tokens=max_new_tokens,
        min_new_tokens=0, eos_token_id=eos_id, pad_token_id=pad_id, use_cache=True,
    )
    out = policy.generate(input_ids=query, attention_mask=query_mask, generation_config=gen)
    response = out[:, query.shape[1]:]
    if response.shape[1] < max_new_tokens:
        fill = response.new_full((response.shape[0], max_new_tokens - response.shape[1]), pad_id)
        response = torch.cat([response, fill], dim=1)
    mask, has_eos = eos_mask(response, eos_id)
    return response.masked_fill(mask == 0, pad_id), mask, has_eos


def apply_missing_eos(raw_score: torch.Tensor, has_eos: torch.Tensor, missing_eos_score: float) -> torch.Tensor:
    return torch.where(has_eos, raw_score, torch.full_like(raw_score, missing_eos_score))


def _chunks(n: int, size: int):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


@torch.no_grad()
def collect(policy, ref, rm, critic, query, query_mask, group, cfg, *, eos_id: int, pad_id: int):
    """Generate one response per row of `query` and score it. Returns the Rollout and the raw RM scores."""
    policy.eval()
    if critic is not None:
        critic.eval()
    responses, masks, eos = [], [], []
    with autocast(cfg.device, cfg.dtype):
        for s in _chunks(query.shape[0], cfg.generation_batch_size):
            r, m, e = generate(
                policy, query[s], query_mask[s], eos_id=eos_id, pad_id=pad_id,
                temperature=cfg.temperature, max_new_tokens=cfg.max_new_tokens,
            )
            responses.append(r), masks.append(m), eos.append(e)
        response, response_mask, has_eos = torch.cat(responses), torch.cat(masks), torch.cat(eos)

        logprobs, ref_logprobs, values, raw = [], [], [], []
        for s in _chunks(query.shape[0], cfg.forward_batch_size):
            args = (query[s], query_mask[s], response[s], response_mask[s])
            logprobs.append(response_logprobs(policy, *args, cfg.temperature))
            ref_logprobs.append(response_logprobs(ref, *args, cfg.temperature))
            raw.append(sequence_scores(rm, *args))
            if critic is not None:
                values.append(response_values(critic, *args))

    raw_score = torch.cat(raw)
    rollout = Rollout(
        query=query, query_mask=query_mask, response=response, response_mask=response_mask,
        logprobs=torch.cat(logprobs), ref_logprobs=torch.cat(ref_logprobs),
        values=torch.cat(values) if critic is not None else None,
        score=apply_missing_eos(raw_score, has_eos, cfg.missing_eos_score), group=group,
    )
    return rollout, raw_score, has_eos


def prompt_indices(iteration: int, count: int, dataset_size: int, seed: int) -> list[int]:
    """Prompts for an iteration: a fresh seeded permutation per pass over the data, so resumption needs no state."""
    out, perms = [], {}
    for pos in range(iteration * count, (iteration + 1) * count):
        epoch, offset = divmod(pos, dataset_size)
        if epoch not in perms:
            gen = torch.Generator().manual_seed(seed * 100003 + epoch)
            perms[epoch] = torch.randperm(dataset_size, generator=gen).tolist()
        out.append(perms[epoch][offset])
    return out
