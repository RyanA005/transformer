#!/usr/bin/env python3
"""
Graded correctness eval for the C→x86 neural compiler.

For each held-out JSONL example the model generates assembly, then we score:

  generated      non-empty asm text
  valid_syntax   gcc assembles the .s file
  links          object links with the saved test driver
  runs           binary executes without crash/timeout
  returns        fraction of test-case return values that match
  arrays         fraction of mutable-array dumps that match
  exact_pass     full stdout matches tests.expected (strict pass)

Summary CSV rates are means over examples (returns/arrays are means of
per-example fractions; missing slots count as 0 for that example).

Example:
  python3 tools/correctness_eval.py \\
    --ckpt model.ckpt --data data_big \\
    --jsonl /path/to/dataset.jsonl --val-ratio 0.1 --limit 64 \\
    --bin ./transformer --out data/curves/correctness.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


CASE_RE = re.compile(r"^t(\d+)(.*)$")
RET_RE = re.compile(r"\bret=(-?\d+)")
ARR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=\[([^\]]*)\]")


def literal(value: int) -> str:
    return str(value) + ("ULL" if value >= 0 else "LL")


def print_value(ctype: str, value: str) -> str:
    if "unsigned" in ctype:
        return f'printf("%llu", (unsigned long long){value});'
    return f'printf("%lld", (long long){value});'


def driver(example: dict) -> str:
    """Same driver layout as neural-compiler-dataset/test.py."""
    signature = example["sig"]
    lines = [
        "#include <stdio.h>",
        "#include <stdlib.h>",
        example["signature"] + ";",
        "int main(void) {",
    ]
    for number, inputs in enumerate(example["tests"]["inputs"]):
        lines.append("{")
        arguments: list[str] = []
        for param in signature["params"]:
            name = "arg_" + param["name"]
            value = inputs[param["name"]]
            if param["kind"] == "array":
                lines.append(
                    f'{param["type"]} *{name} = malloc({len(value)} * sizeof({param["type"]}));'
                )
                for index, item in enumerate(value):
                    lines.append(f"{name}[{index}] = ({param['type']}){literal(item)};")
            else:
                lines.append(f'{param["type"]} {name} = ({param["type"]}){literal(value)};')
            arguments.append(name)
        call = signature["name"] + "(" + ", ".join(arguments) + ")"
        lines.append(f'printf("t{number}");')
        if signature["ret"] == "void":
            lines.append(call + ";")
        else:
            lines.append('printf(" ret=");')
            lines.append(print_value(signature["ret"], call))
        for param in signature["params"]:
            if param["kind"] == "array" and not param["const"]:
                lines.append(f'printf(" {param["name"]}=[");')
                length = len(inputs[param["name"]])
                lines.append(f"for (int j = 0; j < {length}; j++) {{")
                lines.append('if (j) printf(",");')
                lines.append(print_value(param["type"], "arg_" + param["name"] + "[j]"))
                lines.append('} printf("]");')
            if param["kind"] == "array":
                lines.append(f'free(arg_{param["name"]});')
        lines.append('printf("\\n"); }')
    return "\n".join(lines) + "\nreturn 0; }\n"


def run_cmd(
    command: list[str],
    path: Path,
    timeout: float = 30.0,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=path,
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )


def parse_case_line(line: str) -> dict | None:
    m = CASE_RE.match(line.strip())
    if not m:
        return None
    rest = m.group(2)
    case = {"id": int(m.group(1)), "ret": None, "arrays": {}}
    rm = RET_RE.search(rest)
    if rm:
        case["ret"] = rm.group(1)
    for am in ARR_RE.finditer(rest):
        case["arrays"][am.group(1)] = am.group(2)
    return case


def parse_output(text: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in text.splitlines():
        case = parse_case_line(line)
        if case is not None:
            out[case["id"]] = case
    return out


@dataclass
class ExampleScore:
    id: str
    generated: int = 0
    valid_syntax: int = 0
    links: int = 0
    runs: int = 0
    exact_pass: int = 0
    n_cases: int = 0
    n_cases_ran: int = 0
    n_returns: int = 0
    n_returns_ok: int = 0
    n_arrays: int = 0
    n_arrays_ok: int = 0
    return_frac: float = 0.0
    array_frac: float = 0.0
    detail: str = ""
    asm_chars: int = 0

    @property
    def pass_(self) -> int:
        return self.exact_pass


def score_outputs(
    expected_text: str, got_text: str
) -> tuple[float, float, int, int, int, int, int, int]:
    """Compare parsed cases. Returns return_frac, array_frac, and counts."""
    exp = parse_output(expected_text)
    got = parse_output(got_text)
    n_cases = len(exp)
    n_cases_ran = sum(1 for k in exp if k in got)

    n_returns = 0
    n_returns_ok = 0
    n_arrays = 0
    n_arrays_ok = 0
    for cid, ecase in exp.items():
        gcase = got.get(cid)
        if ecase["ret"] is not None:
            n_returns += 1
            if gcase is not None and gcase["ret"] == ecase["ret"]:
                n_returns_ok += 1
        for name, vals in ecase["arrays"].items():
            n_arrays += 1
            if gcase is not None and gcase["arrays"].get(name) == vals:
                n_arrays_ok += 1

    # No return slots (void funcs): credit 1.0 only if every case line appeared.
    if n_returns:
        return_frac = n_returns_ok / n_returns
    else:
        return_frac = 1.0 if n_cases > 0 and n_cases_ran == n_cases else 0.0
    # No mutable arrays: neutral 1.0 so array_rate isn't dragged down.
    array_frac = (n_arrays_ok / n_arrays) if n_arrays else 1.0
    return (
        return_frac,
        array_frac,
        n_cases,
        n_cases_ran,
        n_returns,
        n_returns_ok,
        n_arrays,
        n_arrays_ok,
    )


def evaluate_asm(example: dict, asm: str) -> ExampleScore:
    ex_id = str(example.get("id", ""))
    score = ExampleScore(id=ex_id, asm_chars=len(asm))
    expected = "\n".join(example["tests"]["expected"]) + "\n"

    if not asm.strip():
        score.detail = "empty asm"
        return score
    score.generated = 1

    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "example.s").write_text(asm if asm.endswith("\n") else asm + "\n")
            (path / "driver.c").write_text(driver(example))

            # 1) assemble only — valid syntax
            asm_proc = run_cmd(
                ["gcc", "-std=gnu11", "-O0", "-c", "example.s", "-o", "example.o"],
                path,
                check=False,
            )
            if asm_proc.returncode != 0:
                err = (asm_proc.stderr or asm_proc.stdout or "").strip().splitlines()
                score.detail = err[-1] if err else "assemble failed"
                return score
            score.valid_syntax = 1

            # driver always should compile; if it fails that's an eval bug
            run_cmd(["gcc", "-std=c11", "-O0", "-c", "driver.c", "-o", "driver.o"], path)

            # 2) link
            link_proc = run_cmd(
                [
                    "gcc",
                    "-std=gnu11",
                    "-O0",
                    "-no-pie",
                    "-Wa,--noexecstack",
                    "example.o",
                    "driver.o",
                    "-o",
                    "check",
                ],
                path,
                check=False,
            )
            if link_proc.returncode != 0:
                err = (link_proc.stderr or link_proc.stdout or "").strip().splitlines()
                score.detail = err[-1] if err else "link failed"
                return score
            score.links = 1

            # 3) run
            try:
                run_proc = run_cmd(["./check"], path, timeout=3, check=False)
            except subprocess.TimeoutExpired:
                score.detail = "timeout"
                return score
            if run_proc.returncode != 0:
                err = (run_proc.stderr or run_proc.stdout or "").strip().splitlines()
                score.detail = err[-1] if err else f"run rc={run_proc.returncode}"
                return score
            score.runs = 1
            got = run_proc.stdout or ""

            (
                score.return_frac,
                score.array_frac,
                score.n_cases,
                score.n_cases_ran,
                score.n_returns,
                score.n_returns_ok,
                score.n_arrays,
                score.n_arrays_ok,
            ) = score_outputs(expected, got)

            if got == expected:
                score.exact_pass = 1
                score.detail = "ok"
            else:
                score.detail = (
                    f"partial ret={score.return_frac:.2f} "
                    f"arr={score.array_frac:.2f} "
                    f"cases={score.n_cases_ran}/{score.n_cases}"
                )
            return score
    except subprocess.TimeoutExpired:
        score.detail = "timeout"
        return score
    except Exception as exc:  # noqa: BLE001
        score.detail = str(exc)
        return score


def generate_asm(
    binary: Path,
    ckpt: Path,
    data_dir: Path,
    c_src: str,
    *,
    max_new: int,
    timeout: float,
) -> str:
    proc = subprocess.run(
        [
            str(binary),
            "--generate",
            "--quiet",
            "--ckpt",
            str(ckpt),
            "--data",
            str(data_dir),
            "--prompt",
            c_src,
            "--max-new",
            str(max_new),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"generate failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-500:]}"
        )
    return proc.stdout


def load_eval_examples(
    jsonl: Path,
    *,
    val_ratio: float,
    seed: int,
    limit: int,
) -> list[dict]:
    rows: list[dict] = []
    with jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "c" not in row or "tests" not in row or "sig" not in row:
                continue
            rows.append(row)

    if not rows:
        raise SystemExit(f"no usable examples in {jsonl}")

    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    if val_ratio > 0.0:
        n_val = max(1, int(len(rows) * val_ratio))
        if n_val >= len(rows):
            n_val = len(rows) - 1 if len(rows) > 1 else 1
        chosen = [rows[i] for i in order[:n_val]]
    else:
        chosen = [rows[i] for i in order]

    if limit > 0:
        chosen = chosen[:limit]
    return chosen


SUMMARY_FIELDS = [
    "step",
    "total",
    "generated_rate",
    "syntax_rate",
    "link_rate",
    "run_rate",
    "return_rate",
    "array_rate",
    "pass_rate",
    "ckpt",
]

DETAIL_FIELDS = [
    "index",
    "id",
    "generated",
    "valid_syntax",
    "links",
    "runs",
    "exact_pass",
    "n_cases",
    "n_cases_ran",
    "n_returns",
    "n_returns_ok",
    "n_arrays",
    "n_arrays_ok",
    "return_frac",
    "array_frac",
    "detail",
    "asm_chars",
]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="prepared data dir (vocab.txt)")
    p.add_argument("--jsonl", type=Path, required=True, help="dataset.jsonl with tests")
    p.add_argument("--bin", type=Path, default=Path("./transformer"))
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--limit", type=int, default=64, help="max examples (0 = all holdout)")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--gen-timeout", type=float, default=120.0)
    p.add_argument("--step", type=int, default=-1, help="optional step tag for CSV")
    p.add_argument("--out", type=Path, default=None, help="append/write summary CSV")
    p.add_argument("--details", type=Path, default=None, help="optional per-example CSV")
    args = p.parse_args(argv)

    args.ckpt = args.ckpt.resolve()
    args.data = args.data.resolve()
    args.jsonl = args.jsonl.resolve()
    args.bin = args.bin.resolve()
    if args.out is not None:
        args.out = args.out.resolve()
    if args.details is not None:
        args.details = args.details.resolve()

    if not args.ckpt.is_file():
        print(f"checkpoint not found: {args.ckpt}", file=sys.stderr)
        return 1
    if not args.bin.is_file():
        print(f"binary not found: {args.bin}", file=sys.stderr)
        return 1
    if not (args.data / "vocab.txt").is_file():
        print(f"vocab missing under {args.data}", file=sys.stderr)
        return 1

    examples = load_eval_examples(
        args.jsonl, val_ratio=args.val_ratio, seed=args.seed, limit=args.limit
    )
    print(
        f"correctness eval: {len(examples)} examples "
        f"(val_ratio={args.val_ratio}, seed={args.seed})",
        flush=True,
    )

    scores: list[ExampleScore] = []
    for i, ex in enumerate(examples):
        ex_id = ex.get("id", f"row-{i}")
        try:
            asm = generate_asm(
                args.bin,
                args.ckpt,
                args.data,
                ex["c"],
                max_new=args.max_new,
                timeout=args.gen_timeout,
            )
            score = evaluate_asm(ex, asm)
        except Exception as exc:  # noqa: BLE001
            score = ExampleScore(id=str(ex_id), detail=f"generate error: {exc}")
        if not score.id:
            score.id = str(ex_id)
        scores.append(score)
        tag = "PASS" if score.exact_pass else "FAIL"
        print(
            f"[{i+1}/{len(examples)}] {tag} {score.id} "
            f"syn={score.valid_syntax} link={score.links} run={score.runs} "
            f"ret={score.return_frac:.2f} arr={score.array_frac:.2f} ({score.detail})",
            flush=True,
        )

    total = len(scores)
    summary = {
        "step": args.step,
        "total": total,
        "generated_rate": f"{mean([s.generated for s in scores]):.6f}",
        "syntax_rate": f"{mean([s.valid_syntax for s in scores]):.6f}",
        "link_rate": f"{mean([s.links for s in scores]):.6f}",
        "run_rate": f"{mean([s.runs for s in scores]):.6f}",
        "return_rate": f"{mean([s.return_frac for s in scores]):.6f}",
        "array_rate": f"{mean([s.array_frac for s in scores]):.6f}",
        "pass_rate": f"{mean([s.exact_pass for s in scores]):.6f}",
        "ckpt": str(args.ckpt),
    }
    print(
        "rates "
        f"gen={summary['generated_rate']} "
        f"syntax={summary['syntax_rate']} "
        f"link={summary['link_rate']} "
        f"run={summary['run_rate']} "
        f"ret={summary['return_rate']} "
        f"arr={summary['array_rate']} "
        f"pass={summary['pass_rate']}",
        flush=True,
    )

    if args.details is not None:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
            w.writeheader()
            for i, s in enumerate(scores):
                row = asdict(s)
                row["index"] = i
                # dataclass used exact_pass; ensure field name matches
                w.writerow({k: row.get(k, "") for k in DETAIL_FIELDS})

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not args.out.exists() or args.out.stat().st_size == 0
        with args.out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if write_header:
                w.writeheader()
            w.writerow(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
