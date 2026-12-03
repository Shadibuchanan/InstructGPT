"""python -m igpt.analyze runs/

Aggregates every <run>/eval/iter-*.jsonl under the root by arm and iteration. Confidence intervals come from a
two-level bootstrap: resample seeds, then prompts within each drawn seed. Writes summary.csv (every arm and
iteration), table.md (each arm's last evaluated iteration next to iteration 0) and gold_vs_kl.png.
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
               "prompts": int(np.mean([len(v) for v in by_seed.values()]))}
        for name, get in METRICS.items():
            per_seed = [np.array([get(r) for r in rows], dtype=float) for rows in by_seed.values()]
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
    plot(summary, out / "gold_vs_kl.png")
    print(f"wrote {out / 'summary.csv'}, {out / 'table.md'}, {out / 'gold_vs_kl.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
