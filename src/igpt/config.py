import dataclasses
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    name: str = ""
    advantage: str = "ppo"
    seed: int = 1
    runs_dir: str = "runs"

    policy_model: str = "trl-lib/pythia-1b-deduped-tldr-sft"
    reward_model: str = "trl-lib/pythia-1b-deduped-tldr-rm"
    critic_model: str = ""
    gold_reward_model: str = "trl-lib/pythia-6.9b-deduped-tldr-rm"
    dataset: str = "trl-lib/tldr"
    train_split: str = "train"
    eval_split: str = "validation"
    max_prompt_length: int = 512
    max_train_prompts: int = 0

    device: str = ""
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True

    total_episodes: int = 131072
    rollout_batch_size: int = 512
    k: int = 4
    num_mini_batches: int = 4
    ppo_epochs: int = 4
    generation_batch_size: int = 128
    forward_batch_size: int = 64
    train_micro_batch_size: int = 16

    lr: float = 3e-6
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.0
    cliprange: float = 0.2
    vf_coef: float = 0.1
    cliprange_value: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    kl_coef: float = 0.05
    grpo_eps: float = 1e-4

    temperature: float = 0.7
    max_new_tokens: int = 53
    missing_eos_score: float = -1.0

    save_every: int = 32
    keep_latest: bool = False
    wandb: bool = False
    wandb_project: str = "igpt"

    @property
    def run_dir(self) -> Path:
        return Path(self.runs_dir) / f"{self.name}-s{self.seed}"

    @property
    def num_iterations(self) -> int:
        return self.total_episodes // self.rollout_batch_size


def _read_yaml(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text()) or {}
    base = raw.pop("base", None)
    if base is None:
        return raw
    return {**_read_yaml(path.parent / base), **raw}


def _coerce(name: str, value: str):
    field_types = {f.name: f.type for f in fields(Config)}
    if name not in field_types:
        raise KeyError(f"unknown config key {name!r}")
    kind = field_types[name]
    if kind is bool:
        if value.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"{name} expects a bool, got {value!r}")
        return value.lower() in ("true", "1")
    return kind(value)


def load_config(path: str | Path, overrides: list[str] = (), seed: int | None = None) -> Config:
    path = Path(path)
    values = _read_yaml(path)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        values[key] = _coerce(key, value)
    if seed is not None:
        values["seed"] = seed
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)} in {path}")
    cfg = Config(**values)
    cfg.name = (cfg.name or path.stem).format(advantage=cfg.advantage)
    if not cfg.critic_model:
        cfg.critic_model = cfg.reward_model
    if not cfg.device:
        import torch

        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def provenance() -> dict:
    import torch
    import transformers
    import trl

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "git_commit": commit or "unknown",
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "trl": str(trl.__version__),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
    }


def dump_config(cfg: Config, path: Path) -> None:
    record = {**dataclasses.asdict(cfg), "provenance": provenance()}
    path.write_text(yaml.safe_dump(record, sort_keys=False))


def read_run_config(run_dir: Path) -> Config:
    raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    raw.pop("provenance", None)
    return Config(**raw)
