"""Summarize the saved class project CSVs without rerunning experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from human_aware_rl.ppo.class_project import save_rows


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(directory):
    train = read(directory / "training.csv")
    evaluation = read(directory / "evaluation.csv")
    summary = []
    for policy in sorted({row["policy"] for row in evaluation}):
        selected = [row for row in evaluation if row["policy"] == policy]
        row = dict(policy=policy, episodes=len(selected))
        for metric in ("orders", "reward", "steps"):
            values = np.array([float(r[metric]) for r in selected])
            row[metric + "_mean"] = values.mean()
            row[metric + "_sd"] = values.std(ddof=1) if len(values) > 1 else ""
        row["success_rate"] = np.mean([int(r["orders"]) > 0 for r in selected])
        summary.append(row)
    save_rows(directory / "summary.csv", summary)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    window = min(20, len(train))
    for axis, metric, label in zip(axes, ("reward", "orders"), ("Team reward", "Orders delivered")):
        data = [float(r[metric]) for r in train]
        axis.plot(range(window, len(data)+1), np.convolve(data, np.ones(window)/window, "valid"))
        axis.set(xlabel="Training episode", ylabel=label, title=f"{window}-episode rolling mean")
    axes[2].bar([r["policy"] for r in summary], [r["orders_mean"] for r in summary])
    axes[2].set(title="Held-out evaluation", ylabel="Mean team orders")
    fig.savefig(directory / "performance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
