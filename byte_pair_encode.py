#!/usr/bin/env python3
"""
Byte-level BPE trainer (updated) — writes reverse mapping vocab_token_to_id.txt
and automatically adds three special tokens: <START>, <END>, <UNK>.

Usage example:
    python bpe_trainer_with_specials.py --input sample.txt --vocab_size 10000 --verbose

Outputs:
    - data/vocab.txt
    - data/merges.txt
    - data/vocab_token_to_id.txt  (reverse mapping, includes special tokens with readable names)
"""

import argparse
import collections
import sys
import os
import unicodedata
from typing import List, Tuple, Dict


# ---------------------------
# Utilities
# ---------------------------
def detect_and_read_text(
    path: str,
    verbose: bool = False,
    try_encodings=("utf-8-sig", "utf-8", "cp1252", "latin-1"),
) -> str:
    last_exc = None
    for enc in try_encodings:
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                text = f.read()
            if verbose:
                print(f"Loaded {path} using encoding: {enc}")
            return text
        except Exception as e:
            last_exc = e
            if verbose:
                print(f"Failed reading {path} with encoding {enc}: {e}")
            continue
    try:
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("latin-1")
        if verbose:
            print(f"Fell back to latin-1 decode for {path}.")
        return text
    except Exception as e:
        raise ValueError(
            f"Could not decode file {path}. Last error: {last_exc}\nFallback error: {e}"
        )


def bytes_to_repr(bs: List[int]) -> str:
    """Readable representation for a token's byte sequence (used in vocab.txt)."""
    b = bytes(bs)
    try:
        s = b.decode("utf-8")
        printable = True
        for ch in s:
            if ord(ch) < 32 and ch not in ("\n", "\t", "\r"):
                printable = False
                break
        if printable and len(s) <= 64:
            escaped = s.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
            return f'"{escaped}"'
    except Exception:
        pass
    return " ".join(f"0x{b_:02x}" for b_ in bs)


def sanitize_text(text: str, normalize_unicode: bool = True) -> str:
    if normalize_unicode:
        text = unicodedata.normalize("NFC", text)
    cleaned_chars = []
    for ch in text:
        code = ord(ch)
        if code in (9, 10, 13):
            cleaned_chars.append(ch)
        elif 32 <= code <= 0x10FFFF:
            cleaned_chars.append(ch)
        else:
            continue
    return "".join(cleaned_chars)


# ---------------------------
# Byte-level BPE trainer class
# ---------------------------
class ByteBPETrainer:
    def __init__(self, target_vocab_size: int = 10000):
        if target_vocab_size <= 256:
            raise ValueError(
                "target_vocab_size must be > 256 (initial single-byte tokens)."
            )
        self.target_vocab_size = target_vocab_size

        # token_id -> list[int] (bytes)
        self.token_bytes: Dict[int, List[int]] = {i: [i] for i in range(256)}
        # reverse lookup: bytes tuple -> token_id
        self.byte_seq_to_id: Dict[Tuple[int, ...], int] = {(i,): i for i in range(256)}

        self.compositions: Dict[int, Tuple[int, int]] = (
            {}
        )  # new_id -> (left_id, right_id)
        self.next_id: int = 256

        # corpus as list of token-id sequences
        self.corpus: List[List[int]] = []

        # track special token ids (set after adding)
        self.special_token_ids: Dict[str, int] = {}

    # ---------------------
    # Loading & prepping corpus
    # ---------------------
    def load_text(self, text: str, clean: bool = True):
        if clean:
            text = sanitize_text(text, normalize_unicode=True)
        lines = [ln for ln in text.splitlines() if ln.strip() != ""]
        if not lines:
            raise ValueError("No non-empty lines in provided text.")
        byte_seqs: List[List[int]] = []
        for ln in lines:
            b = ln.encode("utf-8")
            byte_seqs.append([c for c in b])
        self.corpus = [[self.byte_seq_to_id[(b,)] for b in bs] for bs in byte_seqs]

    # ---------------------
    # Pair counting and merge application
    # ---------------------
    def _count_pair_frequencies(self) -> collections.Counter:
        pairs = collections.Counter()
        for seq in self.corpus:
            if len(seq) < 2:
                continue
            prev = seq[0]
            for cur in seq[1:]:
                pairs[(prev, cur)] += 1
                prev = cur
        return pairs

    def _apply_merge(self, left: int, right: int, new_id: int):
        new_corpus = []
        for seq in self.corpus:
            if len(seq) < 2:
                new_corpus.append(seq)
                continue
            out = []
            i = 0
            L = len(seq)
            while i < L:
                if i < L - 1 and seq[i] == left and seq[i + 1] == right:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new_corpus.append(out)
        self.corpus = new_corpus

    # ---------------------
    # Training loop
    # ---------------------
    def train(
        self, verbose: bool = True, min_pair_freq: int = 2, max_iters: int = None
    ):
        iters = 0
        while self.next_id < self.target_vocab_size:
            iters += 1
            pair_counts = self._count_pair_frequencies()
            if not pair_counts:
                if verbose:
                    print("No adjacent pairs found; stopping.")
                break
            most_common_pair, freq = pair_counts.most_common(1)[0]
            if freq < min_pair_freq:
                if verbose:
                    print(
                        f"No pairs with frequency >= {min_pair_freq} (top freq={freq}); stopping."
                    )
                break
            left, right = most_common_pair
            left_bytes = self.token_bytes[left]
            right_bytes = self.token_bytes[right]
            merged_bytes = left_bytes + right_bytes
            merged_key = tuple(merged_bytes)

            if merged_key in self.byte_seq_to_id:
                if verbose:
                    exist_id = self.byte_seq_to_id[merged_key]
                    print(
                        f"Pair {most_common_pair} merges to existing token id {exist_id} -> skipping."
                    )
                del pair_counts[most_common_pair]
                if not pair_counts:
                    if verbose:
                        print(
                            "No more pairs after skipping existing-token merges; stopping."
                        )
                    break
                most_common_pair, freq = pair_counts.most_common(1)[0]
                left, right = most_common_pair
                left_bytes = self.token_bytes[left]
                right_bytes = self.token_bytes[right]
                merged_bytes = left_bytes + right_bytes
                merged_key = tuple(merged_bytes)

            new_id = self.next_id
            self.next_id += 1
            self.token_bytes[new_id] = merged_bytes
            self.byte_seq_to_id[merged_key] = new_id
            self.compositions[new_id] = (left, right)
            self._apply_merge(left, right, new_id)

            if verbose and (new_id < 500 or new_id % 500 == 0):
                print(
                    f"[iter {iters}] created id={new_id} repr={bytes_to_repr(merged_bytes)} freq={freq} vocab_size={len(self.token_bytes)}"
                )

            if max_iters is not None and iters >= max_iters:
                if verbose:
                    print(f"Reached max_iters={max_iters}; stopping.")
                break
        if verbose:
            print(
                f"Training complete. final vocab_size={len(self.token_bytes)} (next_id={self.next_id})"
            )

    # ---------------------
    # Special tokens
    # ---------------------
    def add_special_tokens(
        self,
        start_token: str = "<START>",
        end_token: str = "<END>",
        unk_token: str = "<UNK>",
    ):
        """
        Add special tokens to the vocabulary mapping.
        The tokens are stored using their UTF-8 byte sequences, but the reverse map will
        write the readable token names (e.g. "<START>") for convenience.
        """
        specials = [start_token, end_token, unk_token]
        for tok in specials:
            bseq = list(tok.encode("utf-8"))
            key = tuple(bseq)
            # if token already exists as byte sequence, reuse its id
            if key in self.byte_seq_to_id:
                tid = self.byte_seq_to_id[key]
                self.special_token_ids[tok] = tid
            else:
                tid = self.next_id
                self.next_id += 1
                self.token_bytes[tid] = bseq
                self.byte_seq_to_id[key] = tid
                self.special_token_ids[tok] = tid

    # ---------------------
    # Encoding / decoding
    # ---------------------
    def _build_first_byte_map(self) -> Dict[int, List[Tuple[int, List[int]]]]:
        fbmap: Dict[int, List[Tuple[int, List[int]]]] = {}
        for tid, seq in self.token_bytes.items():
            if not seq:
                continue
            fb = seq[0]
            fbmap.setdefault(fb, []).append((tid, seq))
        for fb in fbmap:
            fbmap[fb].sort(key=lambda x: -len(x[1]))
        return fbmap

    def encode(self, text: str, use_unk_on_mismatch: bool = False) -> List[int]:
        """
        Greedy byte-level encoding -> token ids.
        If use_unk_on_mismatch=True, then for any unmatched single byte we map to <UNK> id
        (if present). By default we fall back to the single-byte token id (0..255).
        """
        b = text.encode("utf-8")
        i = 0
        N = len(b)
        fbmap = self._build_first_byte_map()
        out = []
        unk_id = self.special_token_ids.get("<UNK>")
        while i < N:
            fb = b[i]
            candidates = fbmap.get(fb, [])
            matched = False
            for tid, seq in candidates:
                L = len(seq)
                if i + L <= N and b[i : i + L] == bytes(seq):
                    out.append(tid)
                    i += L
                    matched = True
                    break
            if not matched:
                # fallback: single-byte token id (should always exist)
                if use_unk_on_mismatch and unk_id is not None:
                    out.append(unk_id)
                else:
                    out.append(int(b[i]))  # single-byte token id equals byte value
                i += 1
        return out

    def decode(self, token_ids: List[int]) -> str:
        out_bytes = bytearray()
        for tid in token_ids:
            seq = self.token_bytes.get(tid)
            if seq is None:
                # if tid unknown, attempt to map to <UNK> bytes if available
                unk_tid = self.special_token_ids.get("<UNK>")
                if unk_tid is not None and unk_tid in self.token_bytes:
                    seq = self.token_bytes[unk_tid]
                else:
                    continue
            out_bytes.extend(seq)
        try:
            return out_bytes.decode("utf-8")
        except Exception:
            try:
                return out_bytes.decode("latin-1")
            except Exception:
                return "".join(f"\\x{b:02x}" for b in out_bytes)

    # ---------------------
    # Persistence
    # ---------------------
    def save_vocab(self, vocab_path: str):
        os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
        with open(vocab_path, "w", encoding="utf-8") as f:
            for tid in sorted(self.token_bytes.keys()):
                rep = bytes_to_repr(self.token_bytes[tid])
                f.write(f"{tid}\t{rep}\n")

    def save_merges(self, merges_path: str):
        os.makedirs(os.path.dirname(merges_path) or ".", exist_ok=True)
        with open(merges_path, "w", encoding="utf-8") as f:
            for new_id in sorted(self.compositions.keys()):
                left, right = self.compositions[new_id]
                f.write(f"{new_id}\t{left},{right}\n")

    def save_token_to_id_reverse(
        self, out_path: str, special_token_names: Dict[str, str] = None
    ):
        """
        Save reverse mapping: token_representation <TAB> token_id.
        For most tokens token_representation is the bytes_to_repr() string.
        For special tokens we write the human-readable name (e.g. "<START>") as the key.
        """
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        # Build mapping rep_str -> id
        rep_to_id: Dict[str, int] = {}

        # First include normal tokens
        for tid in sorted(self.token_bytes.keys()):
            rep = bytes_to_repr(self.token_bytes[tid])
            rep_to_id[rep] = tid

        # Overwrite/add entries for special tokens with readable names
        # e.g. "<START>" -> id
        if special_token_names is None:
            special_token_names = {
                "<START>": "<START>",
                "<END>": "<END>",
                "<UNK>": "<UNK>",
            }
        for readable_name, token_key in special_token_names.items():
            # token_key is the literal token string used in add_special_tokens (same as readable_name by default)
            tid = self.special_token_ids.get(token_key)
            if tid is not None:
                rep_to_id[readable_name] = tid

        # Write to file. We prefer to write special tokens first for convenience.
        with open(out_path, "w", encoding="utf-8") as f:
            # write special tokens in stable order if present
            for name in ("<START>", "<END>", "<UNK>"):
                if name in rep_to_id:
                    f.write(f"{name}\t{rep_to_id[name]}\n")
            # write rest (avoid duplicating special tokens)
            for rep, tid in rep_to_id.items():
                if rep in ("<START>", "<END>", "<UNK>"):
                    continue
                f.write(f"{rep}\t{tid}\n")


# ---------------------------
# CLI
# ---------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Byte-level BPE trainer (writes reverse mapping and special tokens)."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input text file (UTF-8 or other; attempts auto-detect).",
    )
    parser.add_argument(
        "--vocab_size",
        "-v",
        type=int,
        default=500,
        help="Target vocab size (including initial 256 bytes).",
    )
    parser.add_argument(
        "--vocab_out", default="data/vocab.txt", help="Output vocab file path."
    )
    parser.add_argument(
        "--merges_out", default="data/merges.txt", help="Output merges file path."
    )
    parser.add_argument(
        "--revmap_out",
        default="data/vocab_token_to_id.txt",
        help="Output reverse map (token_rep <TAB> id).",
    )
    parser.add_argument(
        "--no_clean",
        action="store_true",
        help="Disable text cleaning (control char removal / unicode normalization).",
    )
    parser.add_argument(
        "--min_pair_freq",
        type=int,
        default=2,
        help="Minimum pair frequency to merge (default 2).",
    )
    parser.add_argument(
        "--max_iters", type=int, default=None, help="Max merge iterations (optional)."
    )
    parser.add_argument("--verbose", "-V", action="store_true", help="Verbose output.")
    args = parser.parse_args()

    if args.vocab_size <= 256:
        print(
            "vocab_size must be > 256 (initial single-byte tokens included).",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    text = detect_and_read_text(args.input, verbose=args.verbose)

    trainer = ByteBPETrainer(target_vocab_size=args.vocab_size)
    trainer.load_text(text, clean=not args.no_clean)

    if args.verbose:
        print(f"Corpus loaded. {len(trainer.corpus)} non-empty lines -> sequences.")
        byte_counts = collections.Counter()
        for seq in trainer.corpus:
            for tid in seq:
                byte_counts[tid] += 1
        top_bytes = byte_counts.most_common(10)
        print("Top byte tokens (id -> count):", top_bytes)

    trainer.train(
        verbose=args.verbose, min_pair_freq=args.min_pair_freq, max_iters=args.max_iters
    )

    # Add special tokens and save artifacts
    trainer.add_special_tokens(
        start_token="<START>", end_token="<END>", unk_token="<UNK>"
    )

    trainer.save_vocab(args.vocab_out)
    trainer.save_merges(args.merges_out)
    trainer.save_token_to_id_reverse(args.revmap_out)

    if args.verbose:
        print(f"Saved vocab -> {args.vocab_out}")
        print(f"Saved merges -> {args.merges_out}")
        print(f"Saved reverse mapping -> {args.revmap_out}")

        example = (
            "the traveler reached the edge of the silent valley as dawn began to rise"
        )
        tokids = trainer.encode(example)
        print("Example encode (token ids):", tokids[:60])
        decoded = trainer.decode(tokids)
        print("Decoded back (first 200 chars):", decoded[:200])

        print("Special token ids:", trainer.special_token_ids)


if __name__ == "__main__":
    main()
