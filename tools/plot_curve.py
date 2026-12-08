#!/usr/bin/env python3
"""Plot train loss (down) vs correctness scores (up) from a curve CSV.

Ideal shape: blue loss falling, red eval score rising.

  python3 tools/plot_curve.py data/curves/desktop_overfit.csv
  python3 tools/plot_curve.py data/curves/desktop_overfit.csv -o /tmp/overfit.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


SCORE_COLS = (
    "pass_rate",
    "syntax_rate",
    "link_rate",
    "run_rate",
    "return_rate",
    "array_rate",
)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("step", "").isdigit()]


def fnum(row: dict[str, str], key: str) -> float | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="curve CSV from single_gpu_curve.py")
    p.add_argument(
        "--score",
        default="syntax_rate",
        choices=SCORE_COLS,
        help="eval score column to plot in red (default: syntax_rate)",
    )
    p.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="output PNG (default: next to CSV as <name>_plot.png)",
    )
    p.add_argument("--title", default=None)
    args = p.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("ERROR: need matplotlib — pip install matplotlib", flush=True)
        return 1

    rows = load_rows(args.csv)
    if not rows:
        print(f"ERROR: no rows in {args.csv}", flush=True)
        return 1

    steps_loss: list[int] = []
    loss: list[float] = []
    steps_score: list[int] = []
    score: list[float] = []
    steps_val: list[int] = []
    val: list[float] = []

    for row in rows:
        step = int(row["step"])
        tr = fnum(row, "loss")
        if tr is not None:
            steps_loss.append(step)
            loss.append(tr)
        vl = fnum(row, "val_loss")
        if vl is not None:
            steps_val.append(step)
            val.append(vl)
        sc = fnum(row, args.score)
        if sc is not None:
            steps_score.append(step)
            score.append(sc)

    out = args.out or args.csv.with_name(args.csv.stem + "_plot.png")
    title = args.title or f"{args.csv.name}: loss ↓ / {args.score} ↑"

    fig, ax_loss = plt.subplots(figsize=(9, 5))
    ax_score = ax_loss.twinx()

    (line_loss,) = ax_loss.plot(
        steps_loss, loss, color="#1f77b4", linewidth=1.6, label="loss",
    )
    handles = [line_loss]
    labels = ["loss"]
    if steps_val:
        (line_val,) = ax_loss.plot(
            steps_val,
            val,
            color="#1f77b4",
            linewidth=1.2,
            linestyle="--",
            alpha=0.7,
            label="val_loss",
        )
        handles.append(line_val)
        labels.append("val_loss")

    if steps_score:
        (line_score,) = ax_score.plot(
            steps_score,
            score,
            color="#d62728",
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=args.score,
        )
        handles.append(line_score)
        labels.append(args.score)
    else:
        ax_score.text(
            0.5,
            0.5,
            f"no {args.score} points yet",
            transform=ax_score.transAxes,
            ha="center",
            color="#d62728",
        )

    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss", color="#1f77b4")
    ax_score.set_ylabel(args.score, color="#d62728")
    ax_score.set_ylim(0.0, 1.05)
    ax_loss.tick_params(axis="y", labelcolor="#1f77b4")
    ax_score.tick_params(axis="y", labelcolor="#d62728")
    ax_loss.set_title(title)
    ax_loss.grid(True, alpha=0.25)
    ax_loss.legend(handles, labels, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"wrote {out}", flush=True)
    print(
        f"points: loss={len(loss)} val_loss={len(val)} {args.score}={len(score)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
