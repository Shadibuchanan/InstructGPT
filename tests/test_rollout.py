import torch
from conftest import EOS

from igpt.config import Config
from igpt.models import response_logprobs, sequence_scores
from igpt.rollout import collect, eos_mask, prompt_indices


def test_mask_stops_at_first_eos_even_when_pad_is_eos():
    response = torch.tensor([
        [5, EOS, EOS, EOS],  # EOS then EOS-as-pad
        [5, 6, 7, 3],        # no EOS
        [EOS, 5, EOS, 5],    # EOS first, junk after
    ])
    mask, has_eos = eos_mask(response, EOS)
    assert mask.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]]
    assert has_eos.tolist() == [True, False, True]


def test_logprobs_and_scores_do_not_depend_on_left_padding(tiny_models):
    policy, rm = tiny_models
    short = torch.tensor([[3, 4]])
    long = torch.tensor([[5, 6, 7, 3, 2]])
    response = torch.tensor([[2, 6, EOS, EOS]])
    rmask = torch.tensor([[1, 1, 1, 0]])
    padded = torch.cat([torch.cat([torch.full((1, 3), EOS), short], 1), long])
    padded_mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 1, 1, 1]])
    batch_resp, batch_rmask = response.repeat(2, 1), rmask.repeat(2, 1)

    alone = response_logprobs(policy, short, torch.ones_like(short), response, rmask, 0.7)
    batched = response_logprobs(policy, padded, padded_mask, batch_resp, batch_rmask, 0.7)
    assert torch.allclose(alone[0, :3], batched[0, :3], atol=1e-5)

    score_alone = sequence_scores(rm, short, torch.ones_like(short), response, rmask)
    direct = rm.score(rm.base_model(input_ids=torch.tensor([[3, 4, 2, 6, EOS]])).last_hidden_state)[0, -1, 0]
    score_batched = sequence_scores(rm, padded, padded_mask, batch_resp, batch_rmask)
    assert torch.allclose(score_alone[0], direct, atol=1e-5)
    assert torch.allclose(score_batched[0], direct, atol=1e-5)


def test_collect_gives_missing_eos_score_only_to_responses_without_eos(tiny_models):
    policy, rm = tiny_models
    cfg = Config(device="cpu", dtype="float32", generation_batch_size=4, forward_batch_size=3,
                 temperature=1.0, max_new_tokens=6, missing_eos_score=-7.0)
    torch.manual_seed(0)
    query = torch.randint(1, 8, (16, 4))
    rollout, raw, has_eos = collect(policy, policy, rm, None, query, torch.ones_like(query),
                                    torch.arange(16), cfg, eos_id=EOS, pad_id=EOS)
    assert has_eos.any() and not has_eos.all(), "seed must produce both kinds of response"
    assert (rollout.score[~has_eos] == -7.0).all()
    assert torch.equal(rollout.score[has_eos], raw[has_eos])
    for i in torch.nonzero(has_eos).flatten().tolist():
        n = int(rollout.response_mask[i].sum())
        assert rollout.response[i, n - 1] == EOS and (rollout.response[i, :n - 1] != EOS).all()
        ids = torch.cat([query[i], rollout.response[i, :n]]).unsqueeze(0)
        direct = rm.score(rm.base_model(input_ids=ids).last_hidden_state)[0, -1, 0]
        assert torch.allclose(raw[i], direct, atol=1e-5)
    assert torch.allclose(rollout.logprobs, rollout.ref_logprobs)


def test_prompt_order_covers_each_prompt_once_per_pass_and_is_reproducible():
    n, per_iter = 10, 4
    stream = [i for it in range(5) for i in prompt_indices(it, per_iter, n, seed=3)]
    assert sorted(stream[:10]) == list(range(10))
    assert sorted(stream[10:20]) == list(range(10))
    assert stream[:10] != stream[10:20]
    assert prompt_indices(2, per_iter, n, seed=3) == stream[8:12]
    assert prompt_indices(0, per_iter, n, seed=4) != stream[:4]
