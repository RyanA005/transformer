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
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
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
                meaningful = [line for line in err if not line.startswith("collect2:")]
                score.detail = (meaningful or err or ["link failed"])[-1]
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


FUNC_RE = re.compile(
    r"^(?P<static>static[ \t]+)?"
    r"(?P<ret>(?:const[ \t]+)?(?:unsigned[ \t]+|signed[ \t]+)?"
    r"(?:long[ \t]+long|long|short|int|char|void))"
    r"[ \t]+(?P<name>[A-Za-z_]\w*)[ \t]*\((?P<params>[^)]*)\)\s*\{",
    re.M,
)
LENGTH_NAMES = {
    "n",
    "len",
    "length",
    "count",
    "size",
    "nel",
    "nelem",
    "cnt",
    "nlen",
}
ORACLE_LENGTH = 4
ORACLE_CASES = 4


def _parse_params(param_str: str) -> list[dict] | None:
    text = param_str.strip()
    if text in ("", "void"):
        return []
    params: list[dict] = []
    for raw in text.split(","):
        toks = raw.replace("*", " * ").split()
        if len(toks) < 2:
            return None
        name = toks[-1]
        if not re.match(r"[A-Za-z_]\w*$", name):
            return None
        kind = "array" if "*" in toks[:-1] else "scalar"
        elem = " ".join(t for t in toks[:-1] if t not in ("*", "const"))
        if not elem:
            return None
        params.append({
            "name": name,
            "type": elem,
            "kind": kind,
            "const": "const" in toks[:-1],
        })
    return params


def _case_inputs(params: list[dict], case_i: int) -> dict:
    inputs: dict = {}
    has_array = any(p["kind"] == "array" for p in params)
    scalar_i = 0
    array_i = 0
    signed_pool = [1, -3, 7, 0, 4, -1, 9, 2]
    unsigned_pool = [1, 3, 7, 0, 4, 5, 9, 2]
    for param in params:
        if param["kind"] == "array":
            base = 3 * array_i + case_i
            vals = []
            for k in range(ORACLE_LENGTH):
                value = base + k * 2 - 1
                if "unsigned" in param["type"]:
                    value = abs(value)
                vals.append(value)
            inputs[param["name"]] = vals
            array_i += 1
        elif has_array and param["name"] in LENGTH_NAMES:
            inputs[param["name"]] = ORACLE_LENGTH
        else:
            pool = unsigned_pool if "unsigned" in param["type"] else signed_pool
            inputs[param["name"]] = pool[(scalar_i + case_i) % len(pool)]
            scalar_i += 1
    return inputs


def _public_function(source: str) -> tuple[str, str, str] | None:
    publics = [m for m in FUNC_RE.finditer(source) if not m.group("static")]
    if not publics:
        return None
    match = publics[-1]
    ret = re.sub(r"\s+", " ", match.group("ret").strip())
    if "*" in ret:
        return None
    return ret, match.group("name"), match.group("params")


def _oracle_record(source: str) -> dict:
    """Compile the reference C and record the driver's expected stdout.

    dataset-50000.jsonl stores only ``c`` and ``asm``. Graded correctness needs
    sig/tests, so examples that already have them are used as-is and the rest
    get a deterministic oracle built from the C.
    """
    found = _public_function(source)
    if found is None:
        return {"ok": False, "error": "no public function"}
    ret, name, param_src = found
    params = _parse_params(param_src)
    if params is None:
        return {"ok": False, "error": "unparsed params"}
    signature = f"{ret} {name}({param_src.strip() or 'void'})"
    sig = {"name": name, "ret": ret, "params": params}
    inputs = [_case_inputs(params, i) for i in range(ORACLE_CASES)]
    example = {
        "c": source,
        "sig": sig,
        "signature": signature,
        "tests": {"inputs": inputs, "expected": []},
    }
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "impl.c").write_text(source if source.endswith("\n") else source + "\n")
            (path / "driver.c").write_text(driver(example))
            compile_proc = run_cmd(
                [
                    "gcc",
                    "-std=gnu11",
                    "-O0",
                    "-no-pie",
                    "-Wa,--noexecstack",
                    "driver.c",
                    "impl.c",
                    "-o",
                    "oracle",
                ],
                path,
                check=False,
            )
            if compile_proc.returncode != 0:
                err = (compile_proc.stderr or compile_proc.stdout or "").strip().splitlines()
                return {"ok": False, "error": (err[-1] if err else "oracle compile failed")[:240]}
            try:
                run_proc = run_cmd(["./oracle"], path, timeout=3, check=False)
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "oracle timeout"}
            if run_proc.returncode != 0:
                err = (run_proc.stderr or run_proc.stdout or "").strip().splitlines()
                return {"ok": False, "error": (err[-1] if err else f"oracle rc={run_proc.returncode}")[:240]}
            expected = (run_proc.stdout or "").splitlines()
            if not expected:
                return {"ok": False, "error": "oracle produced no output"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)[:240]}
    return {
        "ok": True,
        "sig": sig,
        "signature": signature,
        "tests": {"inputs": inputs, "expected": expected},
    }


def _load_oracle_cache(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    entries = data.get("entries", {})
    return entries if isinstance(entries, dict) else {}


def _save_oracle_cache(path: Path | None, entries: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"v": 1, "entries": entries}))
    tmp.replace(path)


def attach_tests(example: dict, cache: dict, cache_path: Path | None) -> bool:
    """Fill sig/tests from the example or from a compiled C oracle. False = skip."""
    if example.get("tests") and example.get("sig") and example.get("signature"):
        return True
    source = example.get("c") or ""
    key = hashlib.sha256(source.encode()).hexdigest()
    record = cache.get(key)
    if record is None:
        record = _oracle_record(source)
        cache[key] = record
        _save_oracle_cache(cache_path, cache)
    if not record.get("ok"):
        return False
    example["sig"] = record["sig"]
    example["signature"] = record["signature"]
    example["tests"] = record["tests"]
    return True


def load_eval_examples(
    jsonl: Path,
    *,
    val_ratio: float,
    seed: int,
    limit: int,
    oracle_cache: Path | None = None,
    max_c_chars: int = 0,
    prefer_short: bool = True,
) -> list[dict]:
    rows: list[dict] = []
    with jsonl.open() as f:
        for line_i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "c" not in row:
                continue
            if "id" not in row:
                row["id"] = str(line_i)
            c_len = len(row["c"])
            if max_c_chars > 0 and c_len > max_c_chars:
                continue
            row["_c_len"] = c_len
            rows.append(row)

    if not rows:
        raise SystemExit(f"no usable examples in {jsonl}")

    set_cache = None if oracle_cache is None else oracle_cache.with_name(oracle_cache.name + ".set.json")
    stamp = jsonl.stat().st_mtime_ns
    if set_cache is not None and set_cache.is_file():
        try:
            blob = json.loads(set_cache.read_text())
        except (OSError, json.JSONDecodeError):
            blob = None
        if (
            isinstance(blob, dict)
            and blob.get("jsonl") == str(jsonl)
            and blob.get("seed") == seed
            and blob.get("val_ratio") == val_ratio
            and blob.get("limit") == limit
            and blob.get("max_c_chars") == max_c_chars
            and blob.get("prefer_short") == prefer_short
            and blob.get("mtime_ns") == stamp
            and blob.get("examples")
        ):
            examples = blob["examples"]
            print(f"eval set: {len(examples)} examples (cached)", flush=True)
            return examples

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

    # Prefer short C: generation is autoregressive and dominates wall time.
    if prefer_short:
        chosen.sort(key=lambda r: int(r.get("_c_len", len(r["c"]))))

    cache = _load_oracle_cache(oracle_cache)
    ready: list[dict] = []
    skipped = 0
    for row in chosen:
        row.pop("_c_len", None)
        if attach_tests(row, cache, oracle_cache):
            ready.append(row)
            if limit > 0 and len(ready) >= limit:
                break
        else:
            skipped += 1
    if not ready:
        raise SystemExit(f"no examples with tests or a working C oracle in {jsonl}")
    print(
        f"eval set: {len(ready)} examples "
        f"(skipped {skipped} without a working oracle"
        f"{', short-first' if prefer_short else ''}"
        f"{f', max_c_chars={max_c_chars}' if max_c_chars else ''})",
        flush=True,
    )
    if set_cache is not None:
        payload = {
            "jsonl": str(jsonl),
            "seed": seed,
            "val_ratio": val_ratio,
            "limit": limit,
            "max_c_chars": max_c_chars,
            "prefer_short": prefer_short,
            "mtime_ns": stamp,
            "examples": ready,
        }
        tmp = set_cache.with_suffix(set_cache.suffix + ".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(set_cache)
    return ready


def _score_one(payload: tuple) -> ExampleScore:
    example, binary, ckpt, data_dir, max_new, timeout = payload
    ex_id = str(example.get("id", ""))
    try:
        asm = generate_asm(
            Path(binary),
            Path(ckpt),
            Path(data_dir),
            example["c"],
            max_new=max_new,
            timeout=timeout,
        )
        score = evaluate_asm(example, asm)
    except Exception as exc:  # noqa: BLE001
        score = ExampleScore(id=ex_id, detail=f"generate error: {exc}")
    if not score.id:
        score.id = ex_id
    return score


SUMMARY_FIELDS = [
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
    "ckpt",
]

DETAIL_FIELDS = [
    "step",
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


def _print_score(done: int, total: int, score: ExampleScore) -> None:
    tag = "PASS" if score.exact_pass else "FAIL"
    print(
        f"[{done}/{total}] {tag} {score.id} "
        f"syn={score.valid_syntax} link={score.links} run={score.runs} "
        f"ret={score.return_frac:.2f} arr={score.array_frac:.2f} ({score.detail})",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="prepared data dir (vocab.txt)")
    p.add_argument("--jsonl", type=Path, required=True, help="dataset.jsonl (tests, or c to oracle)")
    p.add_argument("--bin", type=Path, default=Path("./transformer"))
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--limit", type=int, default=64, help="max examples (0 = all holdout)")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--gen-timeout", type=float, default=240.0)
    p.add_argument("--jobs", type=int, default=1, help="parallel generate/score workers")
    p.add_argument(
        "--max-c-chars",
        type=int,
        default=0,
        help="only score examples whose C source is <= this many chars (0 = no cap)",
    )
    p.add_argument(
        "--prefer-short",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="score shortest C first (much faster generations)",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="fast desktop defaults: limit=16 max-new=192 max-c-chars=400 jobs=max(2,ncpu//2)",
    )
    p.add_argument("--offset", type=int, default=0, help="skip this many examples in the eval set")
    p.add_argument("--count", type=int, default=0, help="score at most this many examples (0 = rest)")
    p.add_argument("--json-out", type=Path, default=None, help="write shard sums for a later merge")
    p.add_argument("--step", type=int, default=-1, help="training step tag for the CSV")
    p.add_argument("--loss", default="", help="train loss at --step")
    p.add_argument("--val-loss", default="", help="val loss at --step")
    p.add_argument("--seq-len", default="", help="train seq_len at --step")
    p.add_argument("--example", default="", help="train example index at --step")
    p.add_argument("--oracle-cache", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="append/write summary CSV")
    p.add_argument("--details", type=Path, default=None, help="optional per-example CSV")
    p.add_argument("--append-details", action="store_true")
    args = p.parse_args(argv)

    if args.quick:
        if args.limit == 64:
            args.limit = 16
        if args.max_new == 512:
            args.max_new = 192
        if args.max_c_chars == 0:
            args.max_c_chars = 400
        if args.jobs == 1:
            args.jobs = max(2, (os.cpu_count() or 4) // 2)
        if args.gen_timeout == 240.0:
            args.gen_timeout = 60.0

    args.ckpt = args.ckpt.resolve()
    args.data = args.data.resolve()
    args.jsonl = args.jsonl.resolve()
    args.bin = args.bin.resolve()
    if args.out is not None:
        args.out = args.out.resolve()
    if args.details is not None:
        args.details = args.details.resolve()
    if args.json_out is not None:
        args.json_out = args.json_out.resolve()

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
        args.jsonl,
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
        oracle_cache=args.oracle_cache,
        max_c_chars=args.max_c_chars,
        prefer_short=args.prefer_short,
    )
    if args.offset < 0:
        print("--offset must be >= 0", file=sys.stderr)
        return 1
    if args.offset or args.count > 0:
        end = None if args.count <= 0 else args.offset + args.count
        examples = examples[args.offset:end]
    print(
        f"correctness eval: {len(examples)} examples "
        f"(val_ratio={args.val_ratio}, seed={args.seed}, step={args.step}, "
        f"offset={args.offset})",
        flush=True,
    )
    if not examples:
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps({"n": 0, "details": []}))
        return 0

    payloads = [
        (ex, str(args.bin), str(args.ckpt), str(args.data), args.max_new, args.gen_timeout)
        for ex in examples
    ]
    scores: list[ExampleScore | None] = [None] * len(payloads)
    jobs = max(1, min(args.jobs, len(payloads)))
    done = 0
    if jobs == 1:
        for i, payload in enumerate(payloads):
            scores[i] = _score_one(payload)
            done += 1
            _print_score(done, len(payloads), scores[i])
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_score_one, payload): i for i, payload in enumerate(payloads)}
            for fut in as_completed(futures):
                i = futures[fut]
                scores[i] = fut.result()
                done += 1
                _print_score(done, len(payloads), scores[i])
    scored: list[ExampleScore] = [s for s in scores if s is not None]

    total = len(scored)
    summary = {
        "step": args.step,
        "loss": args.loss,
        "val_loss": args.val_loss,
        "seq_len": args.seq_len,
        "example": args.example,
        "total": total,
        "generated_rate": f"{mean([s.generated for s in scored]):.6f}",
        "syntax_rate": f"{mean([s.valid_syntax for s in scored]):.6f}",
        "link_rate": f"{mean([s.links for s in scored]):.6f}",
        "run_rate": f"{mean([s.runs for s in scored]):.6f}",
        "return_rate": f"{mean([s.return_frac for s in scored]):.6f}",
        "array_rate": f"{mean([s.array_frac for s in scored]):.6f}",
        "pass_rate": f"{mean([s.exact_pass for s in scored]):.6f}",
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
        f"pass={summary['pass_rate']} "
        f"loss={summary['loss']} val={summary['val_loss']}",
        flush=True,
    )

    if args.json_out is not None:
        detail_rows = []
        for i, s in enumerate(scored):
            row = asdict(s)
            row["step"] = args.step
            row["index"] = args.offset + i
            detail_rows.append({k: row.get(k, "") for k in DETAIL_FIELDS})
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({
            "n": total,
            "generated": sum(s.generated for s in scored),
            "syntax": sum(s.valid_syntax for s in scored),
            "link": sum(s.links for s in scored),
            "run": sum(s.runs for s in scored),
            "return_sum": sum(s.return_frac for s in scored),
            "array_sum": sum(s.array_frac for s in scored),
            "exact": sum(s.exact_pass for s in scored),
            "details": detail_rows,
        }))

    if args.details is not None:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        exists = args.details.exists() and args.details.stat().st_size > 0
        mode = "a" if args.append_details and exists else "w"
        with args.details.open(mode, newline="") as f:
            w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
            if mode == "w":
                w.writeheader()
            for i, s in enumerate(scored):
                row = asdict(s)
                row["step"] = args.step
                row["index"] = i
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
