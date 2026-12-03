import pytest
import torch
from conftest import make_rollout

from igpt.advantages import ESTIMATORS, sequence_returns
from igpt.config import Config


def adv_of(name, rollout, **overrides):
    advantages, returns = ESTIMATORS[name].compute(rollout, Config(**overrides))
    return advantages, returns


def per_sequence(advantages):
    return advantages[:, 0]


def test_sequence_return_is_score_minus_kl_penalty():
    r = make_rollout([2.0], [0], [3], kl=[[0.1, 0.2, 0.3, 9.0, 9.0, 9.0]])
    assert sequence_returns(r, kl_coef=0.5).item() == pytest.approx(2.0 - 0.5 * 0.6)


def test_rloo_is_return_minus_mean_of_the_others():
    r = make_rollout([1.0, 2.0, 3.0, 10.0, 20.0, 30.0], [0, 0, 0, 1, 1, 1], [2, 3, 4, 5, 6, 1])
    adv = per_sequence(adv_of("rloo", r)[0])
    assert adv.tolist() == pytest.approx([-1.5, 0.0, 1.5, -15.0, 0.0, 15.0])


def test_rloo_advantages_sum_to_zero_within_each_group():
    torch.manual_seed(0)
    r = make_rollout(torch.randn(12).tolist(), [0] * 4 + [1] * 4 + [2] * 4, [3] * 12, kl=torch.rand(12, 6))
    adv = per_sequence(adv_of("rloo", r, kl_coef=0.1)[0])
    assert adv.view(3, 4).sum(1).abs().max() < 1e-5


def test_grpo_is_invariant_to_affine_rescaling_of_scores():
    scores = torch.tensor([0.3, -1.2, 2.0, 0.7, 5.0, 1.0, -2.0, 0.0])
    group = [0] * 4 + [1] * 4
    a = adv_of("grpo", make_rollout(scores.tolist(), group, [4] * 8))[0]
    b = adv_of("grpo", make_rollout((7 * scores + 3).tolist(), group, [4] * 8))[0]
    assert torch.allclose(a, b, atol=1e-4)
    assert per_sequence(a).view(2, 4).sum(1).abs().max() < 1e-5


def test_dr_grpo_centers_without_rescaling():
    r = make_rollout([1.0, 3.0, 10.0, 30.0], [0, 0, 1, 1], [2, 2, 2, 2])
    assert per_sequence(adv_of("dr_grpo", r)[0]).tolist() == pytest.approx([-1.0, 1.0, -10.0, 10.0])
    scaled = make_rollout([2.0, 6.0, 20.0, 60.0], [0, 0, 1, 1], [2, 2, 2, 2])
    assert per_sequence(adv_of("dr_grpo", scaled)[0]).tolist() == pytest.approx([-2.0, 2.0, -20.0, 20.0])


def test_gae_with_unit_lambda_gamma_and_zero_values_is_reward_to_go():
    kl = [[0.1, 0.2, 0.3, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0, 0.0, 0.0]]
    r = make_rollout([2.0, -1.0], [0, 1], [3, 1], kl=kl, values=torch.zeros(2, 6))
    ppo_adv, returns = adv_of("ppo", r, kl_coef=0.5, gamma=1.0, lam=1.0)
    # rewards row 0: [-0.05, -0.10, -0.15 + 2]; row 1: [-0.2 - 1]
    expected = torch.tensor([[1.70, 1.75, 1.85, 0, 0, 0], [-1.2, 0, 0, 0, 0, 0]])
    assert torch.allclose(returns, expected, atol=1e-6)
    rpp_adv, _ = adv_of("reinforce_pp", r, kl_coef=0.5)
    assert torch.allclose(ppo_adv, rpp_adv, atol=1e-6)


def test_gae_bootstraps_zero_after_the_last_valid_token():
    values = [[1.0, 2.0, 99.0, 99.0, 99.0, 99.0]]
    r = make_rollout([5.0], [0], [2], values=values)
    _, returns = adv_of("ppo", r, kl_coef=0.0, gamma=1.0, lam=0.0)
    # one-step TD: adv_0 = 0 + V_1 - V_0 = 1, adv_1 = 5 + 0 - V_1 = 3; returns = adv + V
    assert returns[0, :2].tolist() == pytest.approx([2.0, 5.0])
    assert returns[0, 2:].abs().max() == 0


def test_whitened_estimators_have_zero_mean_over_valid_tokens_only():
    torch.manual_seed(1)
    lengths = [1, 3, 6, 2]
    r = make_rollout(torch.randn(4).tolist(), [0, 1, 2, 3], lengths, kl=torch.rand(4, 6),
                     values=torch.randn(4, 6))
    mask = r.response_mask.bool()
    for name in ("ppo", "reinforce_pp"):
        adv = adv_of(name, r)[0]
        assert adv[mask].mean().abs() < 1e-5
        assert adv[mask].std() == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("name", sorted(ESTIMATORS))
def test_every_estimator_is_finite_and_zero_outside_the_response(name):
    torch.manual_seed(2)
    lengths = [1, 4, 6, 2, 3, 5, 6, 1]
    r = make_rollout(torch.randn(8).tolist(), [0, 0, 1, 1, 2, 2, 3, 3], lengths, kl=torch.rand(8, 6),
                     values=torch.randn(8, 6) if ESTIMATORS[name].needs_critic else None)
    adv, returns = adv_of(name, r)
    assert torch.isfinite(adv).all()
    assert adv[r.response_mask == 0].abs().max() == 0
    assert (returns is not None) == ESTIMATORS[name].needs_critic


def test_only_ppo_needs_a_critic_and_group_methods_are_grouped():
    assert {n for n, e in ESTIMATORS.items() if e.needs_critic} == {"ppo"}
    assert {n for n, e in ESTIMATORS.items() if e.grouped} == {"rloo", "grpo", "dr_grpo"}
