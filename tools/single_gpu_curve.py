#!/usr/bin/env python3
"""Single-GPU train + correctness curve.

Loss is recorded every step. Correctness is scored and written into the same
CSV every --every steps. One file:

  step,loss,val_loss,seq_len,example,total,generated_rate,syntax_rate,
  link_rate,run_rate,return_rate,array_rate,pass_rate

Training keeps running while a score is in flight. If another checkpoint
lands before that score finishes, the older snapshot is dropped and the
newest one is scored next, so the curve stays current.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HEADER = [
    "step",
    "loss",
    "val_loss",
    "seq_len",
    "example",
    "total",
    "generated_rate",
    "syntax_rate",
    "link_rate",
    "run_rate",
    "return_rate",
    "array_rate",
    "pass_rate",
]
RATE_COLS = HEADER[5:]
TARGET_RATES = (
    "generated_rate",
    "syntax_rate",
    "link_rate",
    "run_rate",
    "return_rate",
    "array_rate",
    "pass_rate",
)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Single-GPU loss and correctness curve")
    p.add_argument(
        "--every",
        type=int,
        default=100,
        help="write a correctness result into the CSV every N training steps",
    )
    p.add_argument("--context", type=int, default=1024, help="model context length")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--val-batches", type=int, default=64)
    p.add_argument("--limit", type=int, default=64, help="correctness examples per score")
    p.add_argument("--jobs", type=int, default=2, help="parallel generations on this machine")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--gen-timeout", type=float, default=240.0)
    p.add_argument("--target", type=float, default=0.9, help="stop when every rate reaches this")
    p.add_argument("--data", type=Path, default=None, help="prepared data dir (default: build from --jsonl)")
    p.add_argument("--jsonl", type=Path, default=None, help="dataset jsonl; required on a fresh checkout")
    p.add_argument("--rebuild", action="store_true", help="rebuild binaries even if they already exist")
    p.add_argument("--out", type=Path, default=here / "data" / "curves" / "cuda_long.csv")
    p.add_argument("--repo", type=Path, default=here)
    return p.parse_args()


def read_loss_rows(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    rows: list[list[str]] = []
    with path.open(newline="") as f:
        for rec in csv.reader(f):
            if not rec or rec[0] == "step":
                continue
            if len(rec) < 5 or not rec[0].isdigit():
                continue
            rows.append(rec[:5])
    return rows


def publish(out: Path, rows: list[list[str]], scores: dict[str, dict[str, str]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for rec in rows:
            row = {
                "step": rec[0],
                "loss": rec[1],
                "val_loss": rec[2],
                "seq_len": rec[3],
                "example": rec[4],
            }
            row.update(scores.get(rec[0], {}))
            w.writerow({k: row.get(k, "") for k in HEADER})
    os.replace(tmp, out)


def need_tools() -> list[str]:
    return [name for name in ("gcc", "make", "nvcc", "nvidia-smi") if shutil.which(name) is None]


def cuda_arch() -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    )
    cap = out.strip().splitlines()[0].strip()
    major, minor = cap.split(".", 1)
    return f"sm_{major}{minor}"


def prepared(path: Path) -> bool:
    return all((path / name).is_file() for name in ("meta.json", "tokens.bin", "lengths.bin", "vocab.txt"))


def ensure_data(repo: Path, args: argparse.Namespace) -> tuple[Path, Path]:
    data = args.data
    jsonl = args.jsonl
    if data is not None:
        data = data.resolve()
        if not prepared(data):
            raise SystemExit(f"ERROR: {data} is not a prepared dataset (need meta.json tokens.bin lengths.bin vocab.txt)")
    elif prepared(repo / "data"):
        data = (repo / "data").resolve()
    elif jsonl is not None:
        data = (repo / "data").resolve()
        print(f"preparing {jsonl} -> {data}", flush=True)
        rc = subprocess.call(
            [
                sys.executable,
                str(repo / "tools" / "prepare_data.py"),
                str(jsonl),
                "-o",
                str(data),
                "--val-ratio",
                str(args.val_ratio),
                "--seed",
                str(args.seed),
            ]
        )
        if rc != 0 or not prepared(data):
            raise SystemExit("ERROR: prepare_data failed")
    else:
        raise SystemExit(
            "ERROR: pass --jsonl /path/to/dataset.jsonl "
            "(or --data pointing at a prepared directory)"
        )
    if jsonl is None:
        raise SystemExit("ERROR: pass --jsonl /path/to/dataset.jsonl so correctness can score generations")
    jsonl = jsonl.resolve()
    if not jsonl.is_file():
        raise SystemExit(f"ERROR: jsonl not found: {jsonl}")
    return data, jsonl


def ensure_bins(repo: Path, rebuild: bool) -> None:
    train_bin = repo / "transformer_cuda_matmul"
    gen_bin = repo / "transformer"
    if not rebuild and train_bin.is_file() and gen_bin.is_file():
        return
    arch = cuda_arch()
    print(f"building CPU binary and CUDA binary for {arch}", flush=True)
    if subprocess.call(["make", "-j", str(os.cpu_count() or 1)], cwd=repo) != 0:
        raise SystemExit("ERROR: make failed")
    if subprocess.call(["make", "cuda-matmul", f"CUDA_ARCH={arch}"], cwd=repo) != 0:
        raise SystemExit("ERROR: make cuda-matmul failed")
    if not train_bin.is_file() or not gen_bin.is_file():
        raise SystemExit("ERROR: build did not produce transformer and transformer_cuda_matmul")


def rates_met(score: dict[str, str], target: float) -> bool:
    try:
        return all(float(score[name]) >= target for name in TARGET_RATES)
    except (KeyError, ValueError):
        return False


def main() -> int:
    args = parse_args()
    if args.every < 1:
        print("ERROR: --every must be >= 1", file=sys.stderr)
        return 1
    if args.context < 2:
        print("ERROR: --context must be >= 2", file=sys.stderr)
        return 1

    repo = args.repo.resolve()
    missing = need_tools()
    if missing:
        print("ERROR: missing tools: " + ", ".join(missing), file=sys.stderr)
        print("A new laptop needs gcc, make, python3, the NVIDIA driver, and nvcc.", file=sys.stderr)
        return 1
    try:
        args.data, args.jsonl = ensure_data(repo, args)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1
    try:
        ensure_bins(repo, args.rebuild)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1

    train_bin = repo / "transformer_cuda_matmul"
    gen_bin = repo / "transformer"
    eval_py = repo / "tools" / "correctness_eval.py"
    log_dir = repo / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    loss_csv = log_dir / "cuda_long_steps.csv"
    train_log = log_dir / "cuda_long_train.log"
    ckpt = repo / "checkpoints" / "curves" / "cuda_long.ckpt"
    snap_dir = repo / "checkpoints" / "curves" / "snaps" / "cuda_long"
    oracle = repo / "checkpoints" / "curves" / "oracle_cache.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    loss_csv.unlink(missing_ok=True)

    cmd = [
        str(train_bin),
        "--data", str(args.data),
        "--val-ratio", str(args.val_ratio),
        "--val-every", "1",
        "--val-batches", str(args.val_batches),
        "--lr", str(args.lr),
        "--wd", str(args.wd),
        "--dim", str(args.dim),
        "--context", str(args.context),
        "--layers", str(args.layers),
        "--heads", str(args.heads),
        "--seed", str(args.seed),
        "--steps", str(args.steps),
        "--save-every", str(args.every),
        "--ckpt", str(ckpt),
        "--log", str(loss_csv),
    ]
    print(
        f"single-gpu curve every={args.every} context={args.context} "
        f"steps={args.steps} out={args.out}",
        flush=True,
    )
    train_f = open(train_log, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=train_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def kill_trainer() -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def on_signal(signum, _frame) -> None:
        kill_trainer()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    scores: dict[str, dict[str, str]] = {}
    published = -1
    offset = 0
    pending: tuple[str, Path] | None = None
    scoring: subprocess.Popen[str] | None = None
    scoring_step: str | None = None
    scoring_snap: Path | None = None
    score_out = log_dir / "cuda_long_score_row.csv"
    score_log = open(log_dir / "cuda_long_score.log", "a")

    def refresh() -> None:
        nonlocal published
        rows = read_loss_rows(loss_csv)
        if len(rows) != published:
            publish(args.out, rows, scores)
            published = len(rows)

    def start_score(step: str, snap: Path) -> subprocess.Popen[str]:
        rows = read_loss_rows(loss_csv)
        match = next((r for r in rows if r[0] == step), None)
        loss = match[1] if match else ""
        val = match[2] if match else ""
        seq = match[3] if match else ""
        example = match[4] if match else ""
        score_out.unlink(missing_ok=True)
        command = [
            sys.executable, "-u", str(eval_py),
            "--ckpt", str(snap),
            "--data", str(args.data),
            "--jsonl", str(args.jsonl),
            "--bin", str(gen_bin),
            "--val-ratio", str(args.val_ratio),
            "--seed", str(args.seed),
            "--limit", str(args.limit),
            "--max-new", str(args.max_new),
            "--gen-timeout", str(args.gen_timeout),
            "--jobs", str(args.jobs),
            "--step", step,
            "--loss", loss,
            "--val-loss", val,
            "--seq-len", seq,
            "--example", example,
            "--oracle-cache", str(oracle),
            "--out", str(score_out),
        ]
        print(f"scoring step {step}", flush=True)
        return subprocess.Popen(
            command,
            stdout=score_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    try:
        while True:
            refresh()
            if train_log.is_file():
                with train_log.open() as f:
                    f.seek(offset)
                    chunk = f.read()
                    offset = f.tell()
                for line in chunk.splitlines():
                    if line.startswith("step ") or line.startswith("saved checkpoint") or line.startswith("ERROR") or "allocation failed" in line:
                        print(line, flush=True)
                    if "allocation failed" in line or "gpu pipeline init failed" in line:
                        print("ERROR: gpu init failed", flush=True)
                        kill_trainer()
                        return 1
                    marker = "saved checkpoint to "
                    if marker in line and " after " in line:
                        try:
                            completed = int(line.rsplit(" after ", 1)[1].split()[0])
                        except ValueError:
                            continue
                        step = str(completed - 1)
                        snap = snap_dir / f"{int(step):08d}.ckpt"
                        try:
                            # The trainer overwrites one checkpoint path.
                            data = ckpt.read_bytes()
                            snap.write_bytes(data)
                        except OSError as exc:
                            print(f"ERROR: snapshot failed: {exc}", flush=True)
                            continue
                        if pending is not None and pending[0] != step:
                            pending[1].unlink(missing_ok=True)
                            print(f"skip stale snapshot step {pending[0]}", flush=True)
                        pending = (step, snap)

            if scoring is not None and scoring.poll() is not None:
                if scoring.returncode == 0 and score_out.is_file():
                    with score_out.open(newline="") as f:
                        found = list(csv.DictReader(f))
                    if found:
                        score = {k: found[-1].get(k, "") for k in RATE_COLS}
                        scores[scoring_step or ""] = score
                        refresh()
                        print(
                            "wrote step "
                            f"{scoring_step} gen={score.get('generated_rate')} "
                            f"syntax={score.get('syntax_rate')} "
                            f"link={score.get('link_rate')} "
                            f"run={score.get('run_rate')} "
                            f"ret={score.get('return_rate')} "
                            f"arr={score.get('array_rate')} "
                            f"pass={score.get('pass_rate')}",
                            flush=True,
                        )
                        if rates_met(score, args.target):
                            print(
                                f"STOP: correctness target met step={scoring_step}",
                                flush=True,
                            )
                            kill_trainer()
                            try:
                                proc.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                            print(f"done — curve {args.out}", flush=True)
                            return 0
                else:
                    print(
                        f"score failed for step {scoring_step} rc={scoring.returncode}",
                        flush=True,
                    )
                if scoring_snap is not None:
                    scoring_snap.unlink(missing_ok=True)
                scoring = None
                scoring_step = None
                scoring_snap = None

            if scoring is None and pending is not None:
                scoring_step, scoring_snap = pending
                pending = None
                scoring = start_score(scoring_step, scoring_snap)

            if proc.poll() is not None and scoring is None and pending is None:
                refresh()
                if proc.returncode != 0:
                    print(f"ERROR: trainer exited {proc.returncode}", flush=True)
                    return proc.returncode
                print(f"done — curve {args.out}", flush=True)
                return 0
            time.sleep(1)
    finally:
        train_f.close()
        score_log.close()
        if scoring is not None and scoring.poll() is None:
            try:
                os.killpg(scoring.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        kill_trainer()


if __name__ == "__main__":
    sys.exit(main())
