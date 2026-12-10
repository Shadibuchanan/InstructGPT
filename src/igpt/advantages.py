"""The one swappable axis: how a Rollout becomes per-token advantages.

Every estimator sees the same KL-shaped per-token reward and returns (advantages, returns), both [B, Lr] and zero
outside the response mask. `returns` is the value target and is None for critic-free estimators.
"""

from dataclasses import dataclass
from typing import Callable

import torch

from igpt.rollout import Rollout


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum()


def masked_whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = masked_mean(x, mask)
    n = mask.sum()
    var = masked_mean((x - mean) ** 2, mask) * n / (n - 1).clamp(min=1)
    return (x - mean) * torch.rsqrt(var + eps) * mask


def token_rewards(r: Rollout, kl_coef: float) -> torch.Tensor:
    """r_t = -kl_coef * (logprob_t - ref_logprob_t), plus the score at the last valid token."""
    mask = r.response_mask.float()
    rewards = -kl_coef * (r.logprobs - r.ref_logprobs) * mask
    last = (r.response_mask.sum(1) - 1).clamp(min=0)
    return rewards.scatter_add(1, last.unsqueeze(1), r.score.float().unsqueeze(1))


def sequence_returns(r: Rollout, kl_coef: float) -> torch.Tensor:
    return token_rewards(r, kl_coef).sum(1)


def _group_mean_std(x: torch.Tensor, group: torch.Tensor):
    n = int(group.max()) + 1
    count = torch.zeros(n, dtype=x.dtype, device=x.device).index_add_(0, group, torch.ones_like(x))
    mean = torch.zeros_like(count).index_add_(0, group, x) / count
    sq = torch.zeros_like(count).index_add_(0, group, (x - mean[group]) ** 2)
    std = (sq / (count - 1).clamp(min=1)).sqrt()
    return mean[group], std[group], count[group]


def _broadcast(adv_seq: torch.Tensor, r: Rollout) -> torch.Tensor:
    return adv_seq.unsqueeze(1) * r.response_mask.float()


def _gae(rewards, values, mask, gamma: float, lam: float):
    values = values * mask
    lr = rewards.shape[1]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(lr)):
        next_value = values[:, t + 1] if t + 1 < lr else torch.zeros_like(last)
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last
    return adv * mask, (adv + values) * mask


def ppo(r: Rollout, cfg):
    mask = r.response_mask.float()
    adv, returns = _gae(token_rewards(r, cfg.kl_coef), r.values.float(), mask, cfg.gamma, cfg.lam)
    return masked_whiten(adv, mask), returns


def rloo(r: Rollout, cfg):
    R = sequence_returns(r, cfg.kl_coef)
    mean, _, count = _group_mean_std(R, r.group)
    leave_one_out = (mean * count - R) / (count - 1)
    return _broadcast(R - leave_one_out, r), None


def grpo(r: Rollout, cfg):
    R = sequence_returns(r, cfg.kl_coef)
    mean, std, _ = _group_mean_std(R, r.group)
    return _broadcast((R - mean) / (std + cfg.grpo_eps), r), None


def dr_grpo(r: Rollout, cfg):
    R = sequence_returns(r, cfg.kl_coef)
    mean, _, _ = _group_mean_std(R, r.group)
    return _broadcast(R - mean, r), None


def reinforce_pp(r: Rollout, cfg):
    mask = r.response_mask.float()
    rewards = token_rewards(r, cfg.kl_coef)
    to_go = rewards.flip(1).cumsum(1).flip(1) * mask
    return masked_whiten(to_go, mask), None


@dataclass(frozen=True)
class Estimator:
    compute: Callable[[Rollout, object], tuple[torch.Tensor, torch.Tensor | None]]
    needs_critic: bool = False
    grouped: bool = False


ESTIMATORS: dict[str, Estimator] = {
    "ppo": Estimator(ppo, needs_critic=True),
    "rloo": Estimator(rloo, grouped=True),
    "grpo": Estimator(grpo, grouped=True),
    "dr_grpo": Estimator(dr_grpo, grouped=True),
    "reinforce_pp": Estimator(reinforce_pp),
}
