import pytest

from igpt import rl
from igpt.config import load_config


def write(path, text):
    path.write_text(text)
    return path


def test_arm_file_inherits_base_and_cli_overrides_win(tmp_path):
    write(tmp_path / "base.yaml", "lr: 1.0e-6\nk: 4\nreward_model: rm\n")
    arm = write(tmp_path / "grpo.yaml", "base: base.yaml\nadvantage: grpo\nk: 8\n")
    cfg = load_config(arm, ["lr=2e-6", "wandb=true", "device=cpu"], seed=7)
    assert (cfg.advantage, cfg.k, cfg.lr, cfg.wandb, cfg.seed) == ("grpo", 8, 2e-6, True, 7)
    assert cfg.name == "grpo" and cfg.run_dir.name == "grpo-s7"
    assert cfg.critic_model == "rm"


def test_name_can_template_the_advantage(tmp_path):
    cfg = load_config(write(tmp_path / "smoke.yaml", 'name: "smoke-{advantage}"\n'), ["advantage=rloo"])
    assert cfg.run_dir.name == "smoke-rloo-s1"


def test_unknown_keys_are_rejected(tmp_path):
    arm = write(tmp_path / "x.yaml", "advantage: ppo\n")
    with pytest.raises(KeyError):
        load_config(arm, ["learning_rate=1e-5"])
    with pytest.raises(KeyError):
        load_config(write(tmp_path / "y.yaml", "kl_coeff: 0.1\n"))


def test_done_run_exits_zero_without_loading_anything(tmp_path):
    missing = str(tmp_path / "missing")
    arm = write(tmp_path / "rloo.yaml",
                f"advantage: rloo\nruns_dir: {tmp_path.as_posix()}/runs\npolicy_model: {missing}\n"
                f"reward_model: {missing}\ndataset: {missing}\ndevice: cpu\n")
    with pytest.raises(Exception):
        rl.main(["--config", str(arm)])
    run_dir = tmp_path / "runs" / "rloo-s1"
    (run_dir / "config.yaml").unlink()
    (run_dir / "DONE").touch()
    assert rl.main(["--config", str(arm)]) == 0
    assert not (run_dir / "config.yaml").exists()


@pytest.mark.slow
def test_scorer_without_tokenizer_files_is_checked_by_model_family(tmp_path):
    from transformers import AutoConfig

    from igpt.models import check_same_tokenizer, load_tokenizer

    tok = load_tokenizer("EleutherAI/pythia-14m")
    config = AutoConfig.from_pretrained("EleutherAI/pythia-14m")
    config.save_pretrained(tmp_path / "covers")
    check_same_tokenizer(tok, str(tmp_path / "covers"))

    config.vocab_size = len(tok) - 1
    config.save_pretrained(tmp_path / "too-small")
    with pytest.raises(ValueError, match="ships no tokenizer"):
        check_same_tokenizer(tok, str(tmp_path / "too-small"))
