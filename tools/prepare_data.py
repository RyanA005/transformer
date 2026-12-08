#!/usr/bin/env python3
"""
Prepare per-example training tensors from neural-compiler JSONL.

Each example becomes:
  <c> + tokenize(c) + <asm> + tokenize(asm) + <eos>

Token split matches src/tokenizer.c: each isspace/ispunct byte is its own
token; otherwise maximal runs of non-separator bytes.

Writes into --out:
  vocab.txt     id\\ttoken  (token escapes: \\n \\t \\r \\\\)
  tokens.bin    int32 ids, examples concatenated
  lengths.bin   uint32 length per example
  meta.json     sizes / specials / stats

With --val-ratio F (0<F<1), also writes --out/train and --out/val using a
shared vocab and a seeded shuffle. The full combined set remains at --out.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from pathlib import Path


SPECIALS = ("<pad>", "<c>", "<asm>", "<eos>")


def isspace_c(ch: str) -> bool:
    # ctype isspace in the C locale
    return ch in " \t\n\r\v\f"


def ispunct_c(ch: str) -> bool:
    # ctype ispunct in the C locale (ASCII)
    o = ord(ch)
    if o < 0x21 or o > 0x7E:
        return False
    return not ("0" <= ch <= "9" or "A" <= ch <= "Z" or "a" <= ch <= "z")


def is_separator(ch: str) -> bool:
    return isspace_c(ch) or ispunct_c(ch)


def split_tokens(content: str) -> list[str]:
    """Match tokenizer.c split_tokens."""
    tokens: list[str] = []
    i = 0
    n = len(content)
    while i < n:
        start = i
        i += 1
        if not is_separator(content[start]):
            while i < n and not is_separator(content[i]):
                i += 1
        tokens.append(content[start:i])
    return tokens


def escape_token(token: str) -> str:
    return (
        token.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )


def unescape_token(token: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(token):
        if token[i] == "\\" and i + 1 < len(token):
            nxt = token[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            elif nxt == "r":
                out.append("\r")
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append(nxt)
            i += 2
            continue
        out.append(token[i])
        i += 1
    return "".join(out)


class Vocab:
    def __init__(self, specials: tuple[str, ...] = SPECIALS) -> None:
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []
        for tok in specials:
            self.add(tok)

    def add(self, token: str) -> int:
        existing = self.token_to_id.get(token)
        if existing is not None:
            return existing
        idx = len(self.id_to_token)
        self.token_to_id[token] = idx
        self.id_to_token.append(token)
        return idx

    def encode(self, tokens: list[str], *, grow: bool) -> list[int]:
        ids: list[int] = []
        for tok in tokens:
            idx = self.token_to_id.get(tok)
            if idx is None:
                if not grow:
                    raise KeyError(f"unknown token: {tok!r}")
                idx = self.add(tok)
            ids.append(idx)
        return ids

    def dump(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for i, tok in enumerate(self.id_to_token):
                f.write(f"{i}\t{escape_token(tok)}\n")


def build_example_ids(c_src: str, asm_src: str, vocab: Vocab, *, grow: bool) -> list[int]:
    c_id = vocab.token_to_id["<c>"]
    asm_id = vocab.token_to_id["<asm>"]
    eos_id = vocab.token_to_id["<eos>"]
    return (
        [c_id]
        + vocab.encode(split_tokens(c_src), grow=grow)
        + [asm_id]
        + vocab.encode(split_tokens(asm_src), grow=grow)
        + [eos_id]
    )


def _length_stats(lengths: list[int]) -> dict:
    sorted_lens = sorted(lengths)

    def percentile(p: float) -> int:
        if not sorted_lens:
            return 0
        idx = min(len(sorted_lens) - 1, int(p * (len(sorted_lens) - 1)))
        return sorted_lens[idx]

    return {
        "min": 0 if not lengths else min(lengths),
        "max": 0 if not lengths else max(lengths),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p99": percentile(0.99),
    }


def _write_split(
    out_dir: Path,
    example_ids: list[list[int]],
    vocab: Vocab,
    *,
    source: str,
    split_name: str,
    parent_meta: dict | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = [len(ids) for ids in example_ids]
    token_count = sum(lengths)

    tokens_path = out_dir / "tokens.bin"
    lengths_path = out_dir / "lengths.bin"
    vocab_path = out_dir / "vocab.txt"
    meta_path = out_dir / "meta.json"

    with tokens_path.open("wb") as tok_f:
        for ids in example_ids:
            tok_f.write(struct.pack(f"<{len(ids)}i", *ids))
    with lengths_path.open("wb") as len_f:
        if lengths:
            len_f.write(struct.pack(f"<{len(lengths)}I", *lengths))

    vocab.dump(vocab_path)

    meta = {
        "source": source,
        "split": split_name,
        "num_examples": len(example_ids),
        "token_count": token_count,
        "vocab_size": len(vocab.id_to_token),
        "specials": {name: vocab.token_to_id[name] for name in SPECIALS},
        "dtype": {"tokens": "int32", "lengths": "uint32"},
        "layout": "<c> + tokenize(c) + <asm> + tokenize(asm) + <eos>",
        "files": {
            "tokens": "tokens.bin",
            "lengths": "lengths.bin",
            "vocab": "vocab.txt",
        },
        "length_stats": _length_stats(lengths),
    }
    if parent_meta is not None:
        meta["parent"] = {
            "num_examples": parent_meta["num_examples"],
            "token_count": parent_meta["token_count"],
            "val_ratio": parent_meta.get("val_ratio"),
            "seed": parent_meta.get("seed"),
        }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def prepare(
    dataset_path: Path,
    out_dir: Path,
    *,
    val_ratio: float = 0.0,
    seed: int = 1337,
    subset: int = 0,
    max_len: int = 0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab()
    rows: list[dict] = []

    with dataset_path.open("r", encoding="utf-8") as src:
        for line_no, line in enumerate(src, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at line {line_no}: {exc}") from exc

            if "c" not in row or "asm" not in row:
                raise SystemExit(f"missing c/asm fields at line {line_no}")
            rows.append(row)

    def example_token_len(c_src: str, asm_src: str) -> int:
        # <c> + c tokens + <asm> + asm tokens + <eos>
        return 1 + len(split_tokens(c_src)) + 1 + len(split_tokens(asm_src)) + 1

    fitting: list[dict] = []
    skipped_long = 0
    for row in rows:
        n = example_token_len(row["c"], row["asm"])
        if max_len > 0 and n > max_len:
            skipped_long += 1
            continue
        fitting.append(row)

    if max_len > 0:
        print(
            f"max_len={max_len}: kept {len(fitting)} examples, "
            f"skipped {skipped_long} longer than context",
            flush=True,
        )

    if subset > 0:
        if subset < 2:
            raise SystemExit("--subset must be >= 2 (need train and val)")
        if len(fitting) < subset:
            raise SystemExit(
                f"only {len(fitting)} examples fit max_len={max_len}, "
                f"need subset={subset} (raise --context / --max-len)"
            )
        rng = random.Random(seed)
        rng.shuffle(fitting)
        fitting = fitting[:subset]

    rows = fitting
    examples: list[list[int]] = []
    for row in rows:
        ids = build_example_ids(row["c"], row["asm"], vocab, grow=True)
        if ids:
            examples.append(ids)

    if subset > 0:
        # Keep the exact overfit slice for correctness scoring.
        subset_jsonl = out_dir / "subset.jsonl"
        with subset_jsonl.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

    lengths = [len(ids) for ids in examples]
    token_count = sum(lengths)
    num_examples = len(examples)

    # Always write the full combined set at out_dir for backward compatibility.
    full_meta = _write_split(
        out_dir,
        examples,
        vocab,
        source=str(dataset_path),
        split_name="all",
    )
    full_meta["val_ratio"] = val_ratio
    full_meta["seed"] = seed
    full_meta["subset"] = subset if subset > 0 else num_examples
    full_meta["max_len"] = max_len

    if val_ratio > 0.0:
        if not (0.0 < val_ratio < 1.0):
            raise SystemExit("--val-ratio must be in (0, 1)")
        if num_examples < 2:
            raise SystemExit("need at least 2 examples to create a val split")

        rng = random.Random(seed)
        order = list(range(num_examples))
        rng.shuffle(order)
        n_val = max(1, int(num_examples * val_ratio))
        if n_val >= num_examples:
            n_val = num_examples - 1
        val_order = order[:n_val]
        train_order = order[n_val:]

        train_examples = [examples[i] for i in train_order]
        val_examples = [examples[i] for i in val_order]

        train_meta = _write_split(
            out_dir / "train",
            train_examples,
            vocab,
            source=str(dataset_path),
            split_name="train",
            parent_meta=full_meta,
        )
        val_meta = _write_split(
            out_dir / "val",
            val_examples,
            vocab,
            source=str(dataset_path),
            split_name="val",
            parent_meta=full_meta,
        )
        full_meta["splits"] = {
            "train": {
                "dir": "train",
                "num_examples": train_meta["num_examples"],
                "token_count": train_meta["token_count"],
            },
            "val": {
                "dir": "val",
                "num_examples": val_meta["num_examples"],
                "token_count": val_meta["token_count"],
            },
        }

    (out_dir / "meta.json").write_text(
        json.dumps(full_meta, indent=2) + "\n", encoding="utf-8"
    )
    return full_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=Path,
        help="path to neural-compiler dataset.jsonl",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("data"),
        help="output directory (default: data)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help="if >0, also write out/train and out/val with a shuffled hold-out",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="shuffle seed used when --val-ratio > 0 (default: 1337)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help="if >0, shuffle then keep only this many examples (overfit sets)",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=0,
        help="if >0, drop examples longer than this many tokens (fit context)",
    )
    args = parser.parse_args(argv)

    if not args.dataset.is_file():
        print(f"dataset not found: {args.dataset}", file=sys.stderr)
        return 1
    if args.val_ratio < 0.0 or args.val_ratio >= 1.0:
        print("--val-ratio must be in [0, 1)", file=sys.stderr)
        return 1
    if args.subset < 0:
        print("--subset must be >= 0", file=sys.stderr)
        return 1
    if args.max_len < 0:
        print("--max-len must be >= 0", file=sys.stderr)
        return 1

    meta = prepare(
        args.dataset,
        args.out,
        val_ratio=args.val_ratio,
        seed=args.seed,
        subset=args.subset,
        max_len=args.max_len,
    )
    print(
        f"wrote {meta['num_examples']} examples, "
        f"{meta['token_count']} tokens, "
        f"vocab_size={meta['vocab_size']} -> {args.out}"
    )
    stats = meta["length_stats"]
    print(
        f"lengths min/p50/p90/p99/max = "
        f"{stats['min']}/{stats['p50']}/{stats['p90']}/{stats['p99']}/{stats['max']}"
    )
    if "splits" in meta:
        train = meta["splits"]["train"]
        val = meta["splits"]["val"]
        print(
            f"split train/val = {train['num_examples']}/{val['num_examples']} "
            f"-> {args.out}/train , {args.out}/val"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
