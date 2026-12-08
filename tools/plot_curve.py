#!/usr/bin/env python3
"""Plot a single_gpu_curve CSV (loss + graded correctness rates)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


RATE_COLS = [
    "generated_rate",
    "syntax_rate",
    "link_rate",
    "run_rate",
    "return_rate",
    "array_rate",
    "pass_rate",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="curve CSV from single_gpu_curve.py")
    p.add_argument("-o", "--out", type=Path, default=None, help="output png (default: next to csv)")
    args = p.parse_args()

    steps: list[int] = []
    loss: list[float] = []
    val: list[tuple[int, float]] = []
    rates: dict[str, list[tuple[int, float]]] = {k: [] for k in RATE_COLS}

    with args.csv.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                step = int(row["step"])
                steps.append(step)
                loss.append(float(row["loss"]))
            except (KeyError, ValueError, TypeError):
                continue
            if row.get("val_loss"):
                try:
                    val.append((step, float(row["val_loss"])))
                except ValueError:
                    pass
            for name in RATE_COLS:
                raw = row.get(name, "")
                if not raw:
                    continue
                try:
                    rates[name].append((step, float(raw)))
                except ValueError:
                    pass

    if not steps:
        raise SystemExit(f"no rows in {args.csv}")

    out = args.out or args.csv.with_suffix(".png")
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax0.plot(steps, loss, color="#1f77b4", lw=1.0, label="train loss")
    if val:
        ax0.scatter([s for s, _ in val], [v for _, v in val],
                    color="#ff7f0e", s=18, zorder=3, label="val loss (score)")
    ax0.set_ylabel("cross-entropy")
    ax0.set_yscale("log")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper right")
    ax0.set_title(args.csv.name)

    for name, color in zip(
        RATE_COLS,
        ["#7f7f7f", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#d62728"],
    ):
        pts = rates[name]
        if not pts:
            continue
        ax1.plot([s for s, _ in pts], [v for _, v in pts],
                 "o-", ms=4, lw=1.2, color=color, label=name.replace("_rate", ""))
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel("step")
    ax1.set_ylabel("correctness rate")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", ncol=2, fontsize=8)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
