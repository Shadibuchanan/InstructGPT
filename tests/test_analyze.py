import json

from igpt import analyze


def write_eval(root, run, arm, seed, iteration, golds, lengths):
    path = root / run / "eval" / f"iter-{iteration:06d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"arm": arm, "seed": seed, "iteration": iteration, "prompt_index": i, "gold_score": g,
         "proxy_score": 0.0, "beats_reference": g > 0, "kl": 0.0, "length": n, "has_eos": True}
        for i, (g, n) in enumerate(zip(golds, lengths))
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_paired_reports_per_prompt_gap_and_length_bins(tmp_path):
    golds = [-0.5, 0.2, 1.0, 3.0]
    lengths = [10, 35, 45, 50]
    write_eval(tmp_path, "ppo-s1", "ppo", 1, 8, golds, lengths)
    write_eval(tmp_path, "ppo-s2", "ppo", 2, 8, golds, lengths)
    write_eval(tmp_path, "rloo-s1", "rloo", 1, 8, [g + 1 for g in golds], lengths)

    assert analyze.main([str(tmp_path), "--n-boot", "50"]) == 0
    text = (tmp_path / "analysis" / "paired.md").read_text()

    assert "| rloo - ppo | 1 | +1.000 [+1.000, +1.000] | +0.250 [" in text
    assert "| ppo seed 1 - seed 2 | 1 | +0.000 [+0.000, +0.000] |" in text
    assert "| rloo | 8 | 0.50 (1) | 1.20 (1) | 3.00 (2) |" in text
