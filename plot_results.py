"""Redraw loss figures from metrics CSVs (needs matplotlib).

    python plot_results.py                  # the README figure: results/metrics.csv -> figures/loss.png
    python plot_results.py --csv results/lr3e-4.csv:3e-4 --csv results/lr1e-4.csv:1e-4 \
        --title "LR ablation, Python" --out figures/ablation.png --column val_loss

Each --csv is PATH or PATH:LABEL. With one CSV both train and validation loss are drawn; with several,
one curve per run for --column (default val_loss), so runs can be compared on one axis.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        rows = {int(r["step"]): r for r in csv.DictReader(f)}  # later rows win after a resume
    return rows, sorted(rows)


def series(rows, steps, column):
    pts = [(s, float(rows[s][column])) for s in steps if rows[s].get(column)]
    return [p[0] for p in pts], [p[1] for p in pts]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", action="append", help="PATH or PATH:LABEL; repeat to overlay runs")
    p.add_argument("--title", default="GPT-2 124M on TinyStories")
    p.add_argument("--out", default="figures/loss.png")
    p.add_argument("--column", default="val_loss", help="metric to overlay when several CSVs are given")
    p.add_argument("--linear", action="store_true", help="linear y axis (default: log)")
    args = p.parse_args()
    specs = args.csv or ["results/metrics.csv"]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    if len(specs) == 1:
        rows, steps = load(specs[0].split(":")[0])
        ax.plot(*series(rows, steps, "train_loss"), lw=0.8, label="train")
        ax.plot(*series(rows, steps, "val_loss"), "o-", ms=3, label="validation")
        ylabel = "cross-entropy"
    else:
        for spec in specs:
            path, _, label = spec.partition(":")
            rows, steps = load(path)
            ax.plot(*series(rows, steps, args.column), "o-", ms=3, lw=1, label=label or path)
        ylabel = args.column
    ax.set(title=args.title, xlabel="step", ylabel=ylabel, yscale="linear" if args.linear else "log")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
