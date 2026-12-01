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
"""

from __future__ import annotations

import argparse
import json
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


def prepare(dataset_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab()

    lengths: list[int] = []
    token_count = 0
    num_examples = 0
    max_len = 0
    min_len = None

    tokens_path = out_dir / "tokens.bin"
    lengths_path = out_dir / "lengths.bin"
    vocab_path = out_dir / "vocab.txt"
    meta_path = out_dir / "meta.json"

    with dataset_path.open("r", encoding="utf-8") as src, tokens_path.open("wb") as tok_f:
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

            ids = build_example_ids(row["c"], row["asm"], vocab, grow=True)
            if not ids:
                continue

            tok_f.write(struct.pack(f"<{len(ids)}i", *ids))
            lengths.append(len(ids))
            token_count += len(ids)
            num_examples += 1
            max_len = max(max_len, len(ids))
            min_len = len(ids) if min_len is None else min(min_len, len(ids))

    with lengths_path.open("wb") as len_f:
        len_f.write(struct.pack(f"<{len(lengths)}I", *lengths))

    vocab.dump(vocab_path)

    sorted_lens = sorted(lengths)
    def percentile(p: float) -> int:
        if not sorted_lens:
            return 0
        idx = min(len(sorted_lens) - 1, int(p * (len(sorted_lens) - 1)))
        return sorted_lens[idx]

    meta = {
        "source": str(dataset_path),
        "num_examples": num_examples,
        "token_count": token_count,
        "vocab_size": len(vocab.id_to_token),
        "specials": {
            name: vocab.token_to_id[name] for name in SPECIALS
        },
        "dtype": {
            "tokens": "int32",
            "lengths": "uint32",
        },
        "layout": "<c> + tokenize(c) + <asm> + tokenize(asm) + <eos>",
        "files": {
            "tokens": "tokens.bin",
            "lengths": "lengths.bin",
            "vocab": "vocab.txt",
        },
        "length_stats": {
            "min": 0 if min_len is None else min_len,
            "max": max_len,
            "p50": percentile(0.50),
            "p90": percentile(0.90),
            "p99": percentile(0.99),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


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
    args = parser.parse_args(argv)

    if not args.dataset.is_file():
        print(f"dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    meta = prepare(args.dataset, args.out)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
