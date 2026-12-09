"""python -m igpt.analyze runs/

Aggregates every <run>/eval/iter-*.jsonl under the root by arm and iteration. Confidence intervals come from a
two-level bootstrap: resample seeds, then prompts within each drawn seed. Writes summary.csv (every arm and
iteration), table.md (each arm's last evaluated iteration next to iteration 0), paired.md (each arm against PPO on
the same prompts, and gold score by response length) and gold_vs_kl.png.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = {
    "gold_score": lambda r: r["gold_score"],
    "win_rate": lambda r: float(r["beats_reference"]),
    "proxy_score": lambda r: r["proxy_score"],
    "kl": lambda r: r["kl"],
    "length": lambda r: r["length"],
    "eos_rate": lambda r: float(r["has_eos"]),
}
ARM_ORDER = ["ppo", "rloo", "grpo", "dr_grpo", "reinforce_pp"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def load_rows(root: Path) -> dict[tuple[str, int], dict[int, list[dict]]]:
    """(arm, iteration) -> seed -> rows."""
    table: dict[tuple[str, int], dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.rglob("eval/iter-*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                table[(row["arm"], row["iteration"])][row["seed"]].append(row)
    return table


def two_level_bootstrap(per_seed: list[np.ndarray], n_boot: int, rng: np.random.Generator):
    point = float(np.mean([x.mean() for x in per_seed]))
    seed_draws = rng.integers(len(per_seed), size=(n_boot, len(per_seed)))
    stats = np.empty(n_boot)
    for b, draw in enumerate(seed_draws):
        stats[b] = np.mean([per_seed[s][rng.integers(len(per_seed[s]), size=len(per_seed[s]))].mean()
                            for s in draw])
    low, high = np.percentile(stats, [2.5, 97.5])
    return point, float(low), float(high)


def summarize(table, n_boot: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for (arm, iteration), by_seed in sorted(table.items()):
        row = {"arm": arm, "iteration": iteration, "seeds": len(by_seed),
               "prompts": int(np.mean([len({r["prompt_index"] for r in v}) for v in by_seed.values()]))}
        for name in METRICS:
            # Runs that share a seed are averaged per prompt, so a repeated run is not resampled as extra prompts.
            per_seed = [np.array(list(per_prompt({0: rows}, name).values())) for rows in by_seed.values()]
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = two_level_bootstrap(per_seed, n_boot, rng)
        out.append(row)
    return out


def arm_sort_key(arm: str):
    base = next((a for a in ARM_ORDER if arm == a or arm.endswith("-" + a)), None)
    return (ARM_ORDER.index(base) if base else len(ARM_ORDER), arm)


def write_table(summary: list[dict], path: Path) -> str:
    by_arm = defaultdict(list)
    for row in summary:
        by_arm[row["arm"]].append(row)
    cols = ["gold_score", "win_rate", "proxy_score", "kl", "length", "eos_rate"]
    lines = ["| arm | iteration | seeds | " + " | ".join(cols) + " |", "|---" * (len(cols) + 3) + "|"]
    for arm in sorted(by_arm, key=arm_sort_key):
        rows = sorted(by_arm[arm], key=lambda r: r["iteration"])
        for row in {r["iteration"]: r for r in (rows[0], rows[-1])}.values():
            cells = [f"{row[c]:.3f} [{row[c + '_lo']:.3f}, {row[c + '_hi']:.3f}]" for c in cols]
            lines.append(f"| {arm} | {row['iteration']} | {row['seeds']} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def per_prompt(by_seed: dict[int, list[dict]], metric: str) -> dict[int, float]:
    """prompt_index -> metric averaged over seeds."""
    values = defaultdict(list)
    for rows in by_seed.values():
        for r in rows:
            values[r["prompt_index"]].append(METRICS[metric](r))
    return {i: float(np.mean(v)) for i, v in values.items()}


def paired_diff(a: dict[int, list[dict]], b: dict[int, list[dict]], metric: str, n_boot: int,
                rng: np.random.Generator) -> str:
    pa, pb = per_prompt(a, metric), per_prompt(b, metric)
    diff = np.array([pa[i] - pb[i] for i in sorted(pa.keys() & pb.keys())])
    low, high = np.percentile(diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(1), [2.5, 97.5])
    return f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]"


def write_paired(table, n_boot: int, seed: int, path: Path, baseline: str = "ppo") -> str | None:
    last = {}
    for arm, iteration in table:
        last[arm] = max(iteration, last.get(arm, iteration))
    if baseline not in last:
        return None
    rng = np.random.default_rng(seed)
    base = table[(baseline, last[baseline])]
    arms = sorted(last, key=arm_sort_key)
    pairs = [(f"{arm} - {baseline}", table[(arm, last[arm])], base) for arm in arms if arm != baseline]
    seeds = sorted(base)
    pairs += [(f"{baseline} seed {s} - seed {t}", {s: base[s]}, {t: base[t]}) for s, t in zip(seeds, seeds[1:])]
    lines = [
        f"Per-prompt difference at each arm's last iteration, each arm averaged over its seeds. The 95% CI resamples "
        f"prompts only, so it leaves out seed variance; the {baseline} seed-vs-seed rows show how large that is.",
        "",
        "| comparison | seeds | gold_score diff | win_rate diff |",
        "|---|---|---|---|",
    ]
    for label, a, b in pairs:
        cells = [paired_diff(a, b, m, n_boot, rng) for m in ("gold_score", "win_rate")]
        lines.append(f"| {label} | {len(a)} | " + " | ".join(cells) + " |")

    bins = [(0, 30), (30, 40), (40, None)]
    labels = [f"{lo}-{hi - 1}" if hi else f">= {lo}" for lo, hi in bins]
    lines += ["", "Mean gold score by response length in tokens (responses), pooled over seeds.", "",
              "| arm | iteration | " + " | ".join(labels) + " |", "|---" * (len(bins) + 2) + "|"]
    keys = [(baseline, 0)] if (baseline, 0) in table else []
    for key in keys + [(arm, last[arm]) for arm in arms]:
        rows = [r for rs in table[key].values() for r in rs]
        cells = []
        for lo, hi in bins:
            gold = [r["gold_score"] for r in rows if r["length"] >= lo and (hi is None or r["length"] < hi)]
            cells.append(f"{np.mean(gold):.2f} ({len(gold)})" if gold else "-")
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def plot(summary: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = sorted({r["arm"] for r in summary}, key=arm_sort_key)
    unknown = [a for a in arms if arm_sort_key(a)[0] == len(ARM_ORDER)]
    # Color follows the arm, not its rank, so dropping one arm never repaints the others.
    slot = {a: arm_sort_key(a)[0] if a not in unknown else len(ARM_ORDER) + unknown.index(a) for a in arms}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    panels = [("gold_score", "Gold RM score"), ("win_rate", "Win rate vs. reference (gold RM)")]
    for ax, (metric, label) in zip(axes, panels):
        for arm in arms:
            i = slot[arm]
            rows = sorted((r for r in summary if r["arm"] == arm), key=lambda r: r["iteration"])
            x = [r["kl"] for r in rows]
            y = [r[metric] for r in rows]
            err = [[r[metric] - r[f"{metric}_lo"] for r in rows], [r[f"{metric}_hi"] - r[metric] for r in rows]]
            color = SERIES[i % len(SERIES)]
            ax.errorbar(x, y, yerr=err, color=color, marker=MARKERS[i % len(MARKERS)], markersize=6,
                        linewidth=2, elinewidth=1, capsize=0, label=arm)
        ax.set_xlabel("KL(policy || SFT), nats per sequence")
        ax.set_ylabel(label)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gold score vs. KL per arm (mean over seeds, 95% two-level bootstrap CI)", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m igpt.analyze")
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="defaults to <root>/analysis")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = args.out or args.root / "analysis"

    table = load_rows(args.root)
    if not table:
        print(f"no eval/iter-*.jsonl under {args.root}; run python -m igpt.evaluate first", file=sys.stderr)
        return 1
    summary = summarize(table, args.n_boot, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(write_table(summary, out / "table.md"))
    paired = write_paired(table, args.n_boot, args.seed, out / "paired.md")
    if paired:
        print(paired)
    plot(summary, out / "gold_vs_kl.png")
    print(f"wrote {out / 'summary.csv'}, {out / 'table.md'}, {out / 'paired.md'}, {out / 'gold_vs_kl.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
