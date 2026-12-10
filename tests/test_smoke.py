"""End to end on CPU with EleutherAI/pythia-14m (downloads it and trl-lib/tldr once)."""

import json
import math
from pathlib import Path

import pytest

from igpt import analyze, evaluate, rl

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "rl" / "smoke.yaml"


def metrics(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.slow
def test_interrupt_resume_finish_evaluate_analyze(tmp_path, monkeypatch, capsys):
    root = tmp_path / "runs"
    common = ["--config", str(SMOKE), f"runs_dir={root.as_posix()}"]

    monkeypatch.setattr(rl, "_stop_requested", True)
    assert rl.main(common + ["advantage=rloo", "total_episodes=24", "save_every=10"]) == 0
    run = root / "smoke-rloo-s1"
    assert [m["iteration"] for m in metrics(run)] == [1]
    assert (run / "latest" / "state.pt").exists() and not (run / "DONE").exists()

    monkeypatch.setattr(rl, "_stop_requested", False)
    assert rl.main(common + ["advantage=rloo", "total_episodes=24", "save_every=10"]) == 0
    assert "resumed" in capsys.readouterr().out
    rows = metrics(run)
    assert [m["iteration"] for m in rows] == [1, 2, 3]
    assert all(math.isfinite(v) for m in rows for v in m.values())
    assert (run / "DONE").exists() and (run / "ckpt-3").is_dir()
    assert not (run / "latest").exists()

    assert rl.main(common + ["advantage=rloo", "total_episodes=24"]) == 0
    assert "already DONE" in capsys.readouterr().out
    assert len(metrics(run)) == 3

    assert rl.main(common + ["advantage=ppo", "keep_latest=true"]) == 0
    assert (root / "smoke-ppo-s1" / "latest" / "critic").is_dir()

    for name in ("smoke-rloo-s1", "smoke-ppo-s1"):
        assert evaluate.main(["--run", str(root / name), "--num-prompts", "4", "--batch-size", "2", "--prune"]) == 0
    assert sorted(p.name for p in (root / "smoke-ppo-s1").glob("ckpt-*")) == ["ckpt-2"]
    evals = [json.loads(line) for line in (run / "eval" / "iter-000003.jsonl").read_text().splitlines()]
    assert len(evals) == 4 and {"gold_score", "beats_reference", "kl"} <= set(evals[0])
    assert sorted(p.name for p in (run / "eval").iterdir()) == ["iter-000000.jsonl", "iter-000003.jsonl"]
    assert evaluate.main(["--run", str(run), "--num-prompts", "4"]) == 0
    assert "already evaluated" in capsys.readouterr().out

    assert analyze.main([str(root), "--n-boot", "50"]) == 0
    out = root / "analysis"
    assert (out / "gold_vs_kl.png").stat().st_size > 0
    table = (out / "table.md").read_text()
    assert "smoke-rloo" in table and "smoke-ppo" in table
