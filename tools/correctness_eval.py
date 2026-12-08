#!/usr/bin/env python3
"""
Correctness eval for the C→x86 neural compiler.

For each held-out JSONL example:
  1. Ask the transformer to generate assembly from example["c"]
  2. Compile generated asm + the dataset's saved test driver
  3. Compare runtime output to example["tests"]["expected"]

Pass rate = (# examples whose generated asm passes the saved tests) / N

This is functional correctness, not cross-entropy closeness.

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
import subprocess
import sys
import tempfile
from pathlib import Path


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


def run(command: list[str], path: Path, timeout: float = 30.0) -> str:
    return subprocess.run(
        command,
        cwd=path,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    ).stdout


def asm_passes_tests(example: dict, asm: str) -> tuple[bool, str]:
    """Return (passed, detail). Uses generated asm only (not gold asm)."""
    if not asm.strip():
        return False, "empty asm"
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "example.s").write_text(asm if asm.endswith("\n") else asm + "\n")
            (path / "driver.c").write_text(driver(example))
            run(["gcc", "-std=c11", "-O0", "-c", "driver.c", "-o", "driver.o"], path)
            run(
                [
                    "gcc",
                    "-std=gnu11",
                    "-O0",
                    "-no-pie",
                    "-Wa,--noexecstack",
                    "example.s",
                    "driver.o",
                    "-o",
                    "check",
                ],
                path,
            )
            got = run(["./check"], path, timeout=3)
            expected = "\n".join(example["tests"]["expected"]) + "\n"
            if got != expected:
                return False, "output mismatch"
            return True, "ok"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or exc.stdout or str(exc)).strip().splitlines()
        return False, (err[-1] if err else "compile/run failed")
    except Exception as exc:  # noqa: BLE001 — surface any eval failure as fail
        return False, str(exc)


def generate_asm(
    binary: Path,
    ckpt: Path,
    data_dir: Path,
    c_src: str,
    *,
    max_new: int,
    timeout: float,
) -> str:
    prompt_file = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
            tf.write(c_src)
            prompt_file = Path(tf.name)
        # --prompt takes the C text; pass via file contents on argv is awkward for
        # multiline, so we use a small wrapper: read file into --prompt.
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
    finally:
        if prompt_file is not None:
            prompt_file.unlink(missing_ok=True)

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

    detail_rows: list[dict] = []
    passed = 0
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
            ok, detail = asm_passes_tests(ex, asm)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"generate error: {exc}"
            asm = ""
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{i+1}/{len(examples)}] {status} {ex_id} ({detail})", flush=True)
        detail_rows.append(
            {
                "index": i,
                "id": ex_id,
                "pass": int(ok),
                "detail": detail,
                "asm_chars": len(asm),
            }
        )

    total = len(examples)
    rate = (passed / total) if total else 0.0
    print(f"pass_rate={rate:.4f} ({passed}/{total})", flush=True)

    if args.details is not None:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["index", "id", "pass", "detail", "asm_chars"])
            w.writeheader()
            w.writerows(detail_rows)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not args.out.exists() or args.out.stat().st_size == 0
        with args.out.open("a", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["step", "passed", "total", "pass_rate", "ckpt"]
            )
            if write_header:
                w.writeheader()
            w.writerow(
                {
                    "step": args.step,
                    "passed": passed,
                    "total": total,
                    "pass_rate": f"{rate:.6f}",
                    "ckpt": str(args.ckpt),
                }
            )

    return 0 if passed == total else 0  # always 0 for pipeline; rate is the metric


if __name__ == "__main__":
    raise SystemExit(main())
