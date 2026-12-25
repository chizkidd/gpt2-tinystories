"""Redraw the loss figure from results/. Run: python plot_results.py (needs matplotlib)"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = {int(r["step"]): r for r in csv.DictReader(open("results/metrics.csv"))}  # later rows win after a resume
steps = sorted(rows)
val = [s for s in steps if rows[s]["val_loss"]]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(steps, [float(rows[s]["train_loss"]) for s in steps], lw=0.8, label="train")
ax.plot(val, [float(rows[s]["val_loss"]) for s in val], "o-", ms=3, label="validation")
ax.set(title="GPT-2 124M on TinyStories", xlabel="step", ylabel="cross-entropy", yscale="log")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("figures/loss.png", dpi=150)
