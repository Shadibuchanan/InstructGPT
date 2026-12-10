import contextlib

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left", truncation_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def check_same_tokenizer(tok, other_model: str) -> None:
    """Scorers read the policy's token ids directly, so they must share its vocabulary.

    Some scorers, such as trl-lib/pythia-6.9b-deduped-tldr-rm, ship no tokenizer files and load as a
    tokenizer of special tokens only. For those, require the policy's model family and an embedding
    table that covers every policy id.
    """
    other = load_tokenizer(other_model)
    if set(other.get_vocab()) <= set(other.all_special_tokens):
        ours, theirs = AutoConfig.from_pretrained(tok.name_or_path), AutoConfig.from_pretrained(other_model)
        if theirs.model_type == ours.model_type and theirs.vocab_size >= len(tok):
            return
        raise ValueError(f"{other_model} ships no tokenizer and its model cannot embed the policy's ids")
    probe = "SUBREDDIT: r/relationships\nTITLE: probe\n\nTL;DR: a short check<|endoftext|>"
    if tok(probe).input_ids != other(probe).input_ids:
        raise ValueError(f"{other_model} tokenizes differently from the policy")


def disable_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    for key in ("hidden_dropout", "attention_dropout", "classifier_dropout", "dropout"):
        if isinstance(getattr(model.config, key, None), float):
            setattr(model.config, key, 0.0)


def _prepare(model, device: str, trainable: bool, gradient_checkpointing: bool):
    disable_dropout(model)
    model.to(device)
    model.eval()
    model.requires_grad_(trainable)
    if trainable and gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


# Weights load in fp32 by default and bf16 enters only through autocast: 3e-6 Adam steps would round away in bf16
# weights, and the frozen reference must run the same numerics as the policy so that KL starts at zero.
def load_policy(name: str, device: str, trainable: bool, gradient_checkpointing: bool = False,
                dtype: torch.dtype = torch.float32):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return _prepare(model, device, trainable, gradient_checkpointing)


def load_scalar_model(name: str, device: str, trainable: bool, gradient_checkpointing: bool = False,
                      dtype: torch.dtype = torch.float32):
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=dtype, num_labels=1)
    return _prepare(model, device, trainable, gradient_checkpointing)


def autocast(device: str, dtype: str):
    if dtype == "float32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=DTYPES[dtype])


def _fp32_head(hidden: torch.Tensor, layer: torch.nn.Linear) -> torch.Tensor:
    # bf16 logits are quantized to ~0.1 at typical magnitudes, which would swamp PPO ratios near 1.
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        bias = None if layer.bias is None else layer.bias.float()
        return F.linear(hidden.float(), layer.weight.float(), bias)


def _joint(query, query_mask, response, response_mask):
    input_ids = torch.cat([query, response], dim=1)
    attention_mask = torch.cat([query_mask, response_mask], dim=1)
    position_ids = (attention_mask.cumsum(1) - 1).clamp(min=0)
    return input_ids, attention_mask, position_ids


def response_logprobs(model, query, query_mask, response, response_mask, temperature: float, with_entropy=False):
    """Log-probs of each response token under `model`, from logits / temperature. Shape [B, Lr]."""
    input_ids, attention_mask, position_ids = _joint(query, query_mask, response, response_mask)
    lr = response.shape[1]
    hidden = model.base_model(
        input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
    ).last_hidden_state[:, -(lr + 1):-1]
    logp_all = F.log_softmax(_fp32_head(hidden, model.get_output_embeddings()) / temperature, dim=-1)
    logprobs = logp_all.gather(-1, response.unsqueeze(-1)).squeeze(-1)
    if not with_entropy:
        return logprobs
    with torch.no_grad():
        entropy = -(logp_all.exp() * logp_all).sum(-1)
    return logprobs, entropy


def token_scalars(model, input_ids, attention_mask, position_ids):
    """The score head applied at every position of a SequenceClassification model. Shape [B, L]."""
    hidden = model.base_model(
        input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
    ).last_hidden_state
    return _fp32_head(hidden, model.score).squeeze(-1)


def response_values(critic, query, query_mask, response, response_mask):
    """V(s_t) for each response token, read at the position that predicts it. Shape [B, Lr]."""
    lq, lr = query.shape[1], response.shape[1]
    scalars = token_scalars(critic, *_joint(query, query_mask, response, response_mask))
    return scalars[:, lq - 1 : lq - 1 + lr]


def sequence_scores(rm, query, query_mask, response, response_mask):
    """RM score read at the last valid response token. Shape [B]."""
    lq = query.shape[1]
    scalars = token_scalars(rm, *_joint(query, query_mask, response, response_mask))
    last = lq + response_mask.sum(1).clamp(min=1) - 1
    return scalars.gather(1, last.unsqueeze(1)).squeeze(1)
