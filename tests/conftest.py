import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, GPTNeoXForSequenceClassification

from igpt.rollout import Rollout

EOS = 0


def make_rollout(score, group, lengths, lr=6, kl=None, values=None):
    """Rollout with responses of the given valid lengths; `kl` is logprobs - ref_logprobs per token."""
    b = len(score)
    mask = (torch.arange(lr).expand(b, lr) < torch.tensor(lengths).unsqueeze(1)).long()
    kl = torch.zeros(b, lr) if kl is None else torch.as_tensor(kl, dtype=torch.float32)
    ref = torch.full((b, lr), -1.0)
    return Rollout(
        query=torch.ones(b, 3, dtype=torch.long), query_mask=torch.ones(b, 3, dtype=torch.long),
        response=torch.ones(b, lr, dtype=torch.long), response_mask=mask,
        logprobs=ref + kl, ref_logprobs=ref,
        values=None if values is None else torch.as_tensor(values, dtype=torch.float32),
        score=torch.as_tensor(score, dtype=torch.float32), group=torch.as_tensor(group),
    )


@pytest.fixture(scope="session")
def tiny_models():
    torch.manual_seed(0)
    config = GPTNeoXConfig(
        vocab_size=8, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        max_position_embeddings=64, eos_token_id=EOS, pad_token_id=EOS, hidden_dropout=0.0,
        attention_dropout=0.0, num_labels=1,
    )
    policy = GPTNeoXForCausalLM(config).eval()
    rm = GPTNeoXForSequenceClassification(config).eval()
    return policy, rm
