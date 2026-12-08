#!/usr/bin/env python3
"""Single-GPU train + correctness curve.

Loss is recorded every step. Correctness is scored into the same CSV every
--every steps. One file:

  step,loss,val_loss,seq_len,example,total,generated_rate,syntax_rate,
  link_rate,run_rate,return_rate,array_rate,pass_rate

Training and GPU scoring share one GPU but never overlap: the trainer is
SIGSTOP'd while correctness_eval runs generate on transformer_cuda_matmul,
then SIGCONT'd. Scoring uses jobs=1 so only one CUDA generate loads at a time.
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
        "--profile",
        choices=("default", "overfit", "longrun"),
        default="default",
        help="overfit=64 examples + frequent scores; longrun=sparse scores",
    )
    p.add_argument(
        "--every",
        type=int,
        default=None,
        help="correctness every N steps (profile default if omitted)",
    )
    p.add_argument("--context", type=int, default=None, help="model context length")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--val-batches", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="correctness examples per score")
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel generate workers (keep 1 for GPU scoring)",
    )
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--gen-timeout", type=float, default=None)
    p.add_argument("--subset", type=int, default=None, help="shuffle+keep N examples (0=all)")
    p.add_argument("--target", type=float, default=0.9, help="stop when every rate reaches this")
    p.add_argument("--no-target-stop", action="store_true", help="never stop early on target rates")
    p.add_argument("--data", type=Path, default=None, help="prepared data dir (default: build from --jsonl)")
    p.add_argument("--jsonl", type=Path, default=None, help="dataset jsonl; required on a fresh checkout")
    p.add_argument("--rebuild", action="store_true", help="rebuild binaries even if they already exist")
    p.add_argument("--force-prepare", action="store_true", help="re-run prepare_data even if data/ exists")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--repo", type=Path, default=here)
    args = p.parse_args()

    profiles = {
        "default": dict(
            every=100, context=512, steps=200000, val_batches=16,
            limit=16, max_new=192, gen_timeout=120.0, subset=0,
            out=here / "data" / "curves" / "cuda_long.csv",
        ),
        "overfit": dict(
            every=500, context=1024, steps=20000, val_batches=8,
            limit=16, max_new=128, gen_timeout=90.0, subset=64,
            out=here / "data" / "curves" / "desktop_overfit.csv",
        ),
        "longrun": dict(
            every=500, context=512, steps=500000, val_batches=8,
            limit=8, max_new=128, gen_timeout=90.0, subset=0,
            out=here / "data" / "curves" / "desktop_longrun.csv",
        ),
    }
    prof = profiles[args.profile]
    for key, val in prof.items():
        cur = getattr(args, key)
        if cur is None:
            setattr(args, key, val)
    if args.jobs < 1:
        args.jobs = 1
    if args.jobs != 1:
        print(
            f"warning: --jobs {args.jobs} with GPU scoring can OOM; forcing jobs=1",
            flush=True,
        )
        args.jobs = 1
    return args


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
            scored = scores.get(rec[0], {})
            row = {
                "step": rec[0],
                "loss": rec[1],
                # Prefer CE measured at score time; train log leaves this blank.
                "val_loss": scored.get("val_loss") or rec[2],
                "seq_len": rec[3],
                "example": rec[4],
            }
            row.update({k: v for k, v in scored.items() if k != "val_loss"})
            w.writerow({k: row.get(k, "") for k in HEADER})
    os.replace(tmp, out)


def need_tools() -> list[str]:
    return [name for name in ("gcc", "make", "nvcc", "nvidia-smi") if shutil.which(name) is None]


def cuda_arch() -> str:
    env = os.environ.get("CUDA_ARCH", "").strip()
    if env:
        return env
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
    jsonl = args.jsonl
    if jsonl is None:
        raise SystemExit("ERROR: pass --jsonl /path/to/dataset.jsonl so correctness can score generations")
    jsonl = jsonl.resolve()
    if not jsonl.is_file():
        raise SystemExit(f"ERROR: jsonl not found: {jsonl}")

    max_len = int(args.context) if args.context else 0
    if args.data is not None:
        data = args.data.resolve()
    elif args.subset and args.subset > 0:
        data = (repo / "data" / f"overfit_{args.subset}_ctx{max_len}").resolve()
    else:
        data = (repo / "data").resolve()

    need_prepare = args.force_prepare or not prepared(data)
    if not need_prepare and (args.subset or max_len):
        # Re-prepare if subset / context filter changed.
        try:
            meta = __import__("json").loads((data / "meta.json").read_text())
            if args.subset and int(meta.get("subset", -1)) != int(args.subset):
                need_prepare = True
            if max_len and int(meta.get("max_len", -1)) != max_len:
                need_prepare = True
        except (OSError, ValueError, TypeError):
            need_prepare = True

    if need_prepare:
        print(
            f"preparing {jsonl} -> {data}"
            + (f" (subset={args.subset})" if args.subset else "")
            + (f" (max_len={max_len})" if max_len else ""),
            flush=True,
        )
        cmd = [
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
        if args.subset and args.subset > 0:
            cmd.extend(["--subset", str(args.subset)])
        if max_len > 0 and (args.subset and args.subset > 0):
            # Overfit: every kept example must fit in the model window.
            cmd.extend(["--max-len", str(max_len)])
        rc = subprocess.call(cmd)
        if rc != 0 or not prepared(data):
            raise SystemExit("ERROR: prepare_data failed")
    elif not prepared(data):
        raise SystemExit(
            f"ERROR: {data} is not a prepared dataset "
            "(need meta.json tokens.bin lengths.bin vocab.txt)"
        )
    score_jsonl = jsonl
    subset_jsonl = data / "subset.jsonl"
    if args.subset and args.subset > 0 and subset_jsonl.is_file():
        score_jsonl = subset_jsonl
    return data, score_jsonl


def ensure_bins(repo: Path, rebuild: bool) -> None:
    train_bin = repo / "transformer_cuda_matmul"
    if not rebuild and train_bin.is_file():
        return
    arch = cuda_arch()
    print(f"building CUDA binary for {arch}", flush=True)
    if subprocess.call(["make", "cuda-matmul", f"CUDA_ARCH={arch}", "-j", str(os.cpu_count() or 1)], cwd=repo) != 0:
        raise SystemExit("ERROR: make cuda-matmul failed")
    if not train_bin.is_file():
        raise SystemExit("ERROR: build did not produce transformer_cuda_matmul")


def rates_met(score: dict[str, str], target: float) -> bool:
    try:
        return all(float(score[name]) >= target for name in TARGET_RATES)
    except (KeyError, ValueError):
        return False


def stop_trainer(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGSTOP)
    except ProcessLookupError:
        pass


def cont_trainer(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGCONT)
    except ProcessLookupError:
        pass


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

    # Train + generate share the same CUDA binary; never overlap on the GPU.
    gpu_bin = repo / "transformer_cuda_matmul"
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

    train_data = args.data
    val_data: Path | None = None
    train_split = args.data / "train"
    val_split = args.data / "val"
    if prepared(train_split) and prepared(val_split):
        train_data = train_split
        val_data = val_split

    cmd = [
        str(gpu_bin),
        "--data", str(train_data),
        # CE val_loss is measured only during score (--eval-val), not every step.
        "--val-every", "0",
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
    if val_data is not None:
        cmd.extend(["--val-data", str(val_data)])
    else:
        cmd.extend(["--val-ratio", str(args.val_ratio)])
    print(
        f"single-gpu curve profile={args.profile} every={args.every} "
        f"context={args.context} steps={args.steps} subset={args.subset} "
        f"limit={args.limit} max_new={args.max_new} gpu_score=1 "
        f"out={args.out}",
        flush=True,
    )
    train_f = open(train_log, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=train_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    trainer_stopped = False

    def kill_trainer() -> None:
        nonlocal trainer_stopped
        if proc.poll() is None:
            try:
                # CONT first so a stopped group still receives TERM.
                os.killpg(proc.pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
            trainer_stopped = False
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
    score_log_offset = 0
    pending: tuple[str, Path] | None = None
    scoring: subprocess.Popen[str] | None = None
    scoring_step: str | None = None
    scoring_snap: Path | None = None
    score_out = log_dir / "cuda_long_score_row.csv"
    score_log_path = log_dir / "cuda_long_score.log"
    score_log = open(score_log_path, "a")

    def refresh() -> None:
        nonlocal published
        rows = read_loss_rows(loss_csv)
        if len(rows) != published:
            publish(args.out, rows, scores)
            published = len(rows)

    def drain_score_log() -> None:
        """Mirror correctness_eval output to the console while train is paused."""
        nonlocal score_log_offset
        score_log.flush()
        if not score_log_path.is_file():
            return
        with score_log_path.open() as f:
            f.seek(score_log_offset)
            chunk = f.read()
            score_log_offset = f.tell()
        for line in chunk.splitlines():
            print(f"[score] {line}", flush=True)

    def measure_val_loss(snap: Path) -> str:
        cmd_val = [
            str(gpu_bin),
            "--eval-val",
            "--ckpt", str(snap),
            "--data", str(train_data),
            "--val-batches", str(args.val_batches),
            "--seed", str(args.seed),
        ]
        if val_data is not None:
            cmd_val.extend(["--val-data", str(val_data)])
        else:
            cmd_val.extend(["--val-ratio", str(args.val_ratio)])
        print(f"[score] measuring CE val_loss on {snap.name} …", flush=True)
        try:
            out = subprocess.check_output(cmd_val, text=True, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            print(f"[score] eval-val failed:\n{exc.output}", flush=True)
            return ""
        for line in out.splitlines():
            print(f"[score] {line}", flush=True)
            if line.startswith("val_loss="):
                return line.split("=", 1)[1].strip()
        print(f"[score] eval-val produced no val_loss line", flush=True)
        return ""

    def start_score(step: str, snap: Path) -> subprocess.Popen[str]:
        nonlocal trainer_stopped, score_log_offset
        rows = read_loss_rows(loss_csv)
        match = next((r for r in rows if r[0] == step), None)
        loss = match[1] if match else ""
        seq = match[3] if match else ""
        example = match[4] if match else ""
        score_out.unlink(missing_ok=True)
        # Free the GPU: freeze training before CE val + CUDA generate.
        stop_trainer(proc)
        trainer_stopped = True
        print(f"[score] train paused at step {step}", flush=True)
        val = measure_val_loss(snap)
        if val:
            scores.setdefault(step, {})["val_loss"] = val
            refresh()
        # Overfit subsets: score the same kept examples (val_ratio 0 = all).
        score_val_ratio = 0.0 if (args.subset and args.subset > 0) else args.val_ratio
        command = [
            sys.executable, "-u", str(eval_py),
            "--ckpt", str(snap),
            "--data", str(args.data),
            "--jsonl", str(args.jsonl),
            "--bin", str(gpu_bin),
            "--val-ratio", str(score_val_ratio),
            "--seed", str(args.seed),
            "--limit", str(args.limit),
            "--max-new", str(args.max_new),
            "--gen-timeout", str(args.gen_timeout),
            "--jobs", "1",
            "--step", step,
            "--loss", loss,
            "--val-loss", val,
            "--seq-len", seq,
            "--example", example,
            "--oracle-cache", str(oracle),
            "--out", str(score_out),
        ]
        print(f"[score] correctness scoring step {step} (GPU generate) …", flush=True)
        score_log.flush()
        score_log_offset = score_log_path.stat().st_size if score_log_path.is_file() else 0
        return subprocess.Popen(
            command,
            stdout=score_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    try:
        while True:
            refresh()
            if scoring is not None:
                drain_score_log()
            if train_log.is_file() and not trainer_stopped:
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
                            data = ckpt.read_bytes()
                            snap.write_bytes(data)
                        except OSError as exc:
                            print(f"ERROR: snapshot failed: {exc}", flush=True)
                            continue
                        # With train paused during scores we rarely stack pending;
                        # still keep only the newest if one races in.
                        if pending is not None and pending[0] != step:
                            pending[1].unlink(missing_ok=True)
                            print(f"skip stale snapshot step {pending[0]}", flush=True)
                        pending = (step, snap)

            if scoring is not None and scoring.poll() is not None:
                drain_score_log()
                if scoring.returncode == 0 and score_out.is_file():
                    with score_out.open(newline="") as f:
                        found = list(csv.DictReader(f))
                    if found:
                        score = {k: found[-1].get(k, "") for k in RATE_COLS}
                        slot = scores.setdefault(scoring_step or "", {})
                        # Keep val_loss measured just before this score.
                        score.pop("val_loss", None)
                        slot.update(score)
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
                        if not args.no_target_stop and rates_met(score, args.target):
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
                if trainer_stopped:
                    cont_trainer(proc)
                    trainer_stopped = False
                    print("train resumed", flush=True)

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
