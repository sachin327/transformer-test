#!/usr/bin/env python3
"""
Tokenizer class that loads:
  - merges.txt          (format: new_id<TAB>left_id,right_id OR "new_id left_id right_id")
  - vocab_token_to_id.txt (format: token_representation<TAB>token_id)  <- reverse map
  - vocab.txt           (format: token_id<TAB>token_representation)

and provides:
  - Tokenizer.encode(text: str) -> List[int]
  - Tokenizer.decode(ids: List[int]) -> str

Notes:
- Works at the byte level. Token representations in vocab are either:
    * quoted UTF-8 strings like   "the"
    * sequences of hex bytes like 0x61 0x62
- Greedy longest-match encoding is used (prefer longest token matching current byte slice).
- decode attempts utf-8, falls back to latin-1, otherwise returns escaped hex.
"""
from typing import Dict, List, Tuple, Optional
import os
import re
import collections


# -----------------------
# Helpers for parsing
# -----------------------
def parse_vocab_line(line: str) -> Optional[Tuple[int, str]]:
    line = line.strip()
    if not line:
        return None
    parts = line.split("\t", 1)
    if len(parts) != 2:
        return None
    try:
        tid = int(parts[0].strip())
    except:
        return None
    rep = parts[1].strip()
    return tid, rep


def parse_revmap_line(line: str) -> Optional[Tuple[str, int]]:
    line = line.rstrip("\n")
    if not line:
        return None
    parts = line.split("\t", 1)
    if len(parts) != 2:
        return None
    rep = parts[0].strip()
    try:
        tid = int(parts[1].strip())
    except:
        return None
    return rep, tid


def repr_to_bytes(rep: str) -> List[int]:
    """
    Convert a token representation (from vocab.txt or revmap) to list of ints (bytes).
    Accepts:
      - quoted strings: "the\n"  (supports common escapes)
      - hex sequences: 0x61 0x62
      - plain ascii token (fallback): the
    """
    rep = rep.strip()
    # quoted
    if len(rep) >= 2 and rep[0] == '"' and rep[-1] == '"':
        inner = rep[1:-1]
        # interpret escape sequences (\\n, \\t, etc) by using unicode_escape on the bytes
        try:
            decoded = bytes(inner, "utf-8").decode("unicode_escape")
            return list(decoded.encode("utf-8"))
        except Exception:
            # fallback: treat raw inner as utf-8
            return list(inner.encode("utf-8"))
    # hex tokens
    parts = rep.split()
    hex_like = all(
        p.startswith("0x") or p.startswith("0X") or p.isdigit() for p in parts
    )
    if hex_like:
        out = []
        for p in parts:
            p = p.strip()
            if p.startswith("0x") or p.startswith("0X"):
                try:
                    out.append(int(p, 16))
                    continue
                except:
                    pass
            if p.isdigit():
                out.append(int(p))
                continue
            # fallback: try encode
            out.extend(p.encode("utf-8"))
        return out
    # fallback: treat as plain text token (no quotes) -> utf-8 bytes
    return list(rep.encode("utf-8"))


def parse_merges_line(line: str) -> Optional[Tuple[int, int, int]]:
    """
    Accept lines like:
      new_id<TAB>left_id,right_id
      or: new_id left_id right_id
    Returns (new_id, left_id, right_id)
    """
    line = line.strip()
    if not line:
        return None
    if "\t" in line:
        left = line.split("\t", 1)[1].strip()
        try:
            new_id = int(line.split("\t", 1)[0].strip())
        except:
            # fallback to space-split parse
            parts = line.split()
            if len(parts) >= 3:
                try:
                    new_id = int(parts[0])
                    left = parts[1] + " " + parts[2]
                except:
                    return None
            else:
                return None
        if "," in left:
            lstr, rstr = left.split(",", 1)
        else:
            parts = left.split()
            if len(parts) >= 2:
                lstr, rstr = parts[0], parts[1]
            else:
                return None
        try:
            return new_id, int(lstr.strip()), int(rstr.strip())
        except:
            return None
    else:
        parts = line.split()
        if len(parts) >= 3:
            try:
                return int(parts[0]), int(parts[1]), int(parts[2])
            except:
                return None
    return None


# -----------------------
# Tokenizer class
# -----------------------
class Tokenizer:
    def __init__(
        self,
        vocab_path: str = "data/vocab.txt",
        revmap_path: str = "data/vocab_token_to_id.txt",
        merges_path: str = "data/merges.txt",
    ):
        """
        Initialize and load token tables from files.
        """
        self.vocab_path = vocab_path
        self.revmap_path = revmap_path
        self.merges_path = merges_path

        # token_id -> list[int] (byte sequence)
        self.token_bytes: Dict[int, List[int]] = {}
        # reverse mapping textual representation -> id (optional)
        self.text_to_id: Dict[str, int] = {}
        # composition map new_id -> (left_id, right_id)
        self.compositions: Dict[int, Tuple[int, int]] = {}

        # first-byte lookup for greedy longest-match: fb -> [(tid, seq), ...] sorted by len(seq) desc
        self._fbmap: Dict[int, List[Tuple[int, List[int]]]] = {}

        self._load_files_and_build()

    # -----------------------
    # Loading helpers
    # -----------------------
    def _load_vocab(self) -> Dict[int, List[int]]:
        token_bytes: Dict[int, List[int]] = {}
        if not os.path.exists(self.vocab_path):
            return token_bytes
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                parsed = line.strip()
                if not parsed:
                    continue
                p = parsed.split("\t", 1)
                if len(p) != 2:
                    continue
                try:
                    tid = int(p[0].strip())
                except:
                    continue
                rep = p[1].strip()
                try:
                    token_bytes[tid] = repr_to_bytes(rep)
                except Exception:
                    # skip unparsable
                    continue
        return token_bytes

    def _load_revmap(self) -> Dict[str, int]:
        rev = {}
        if not os.path.exists(self.revmap_path):
            return rev
        with open(self.revmap_path, "r", encoding="utf-8") as f:
            for line in f:
                parsed = parse_revmap_line(line)
                if parsed is None:
                    continue
                rep, tid = parsed
                rev[rep] = tid
        return rev

    def _load_merges(self) -> Dict[int, Tuple[int, int]]:
        comp = {}
        if not os.path.exists(self.merges_path):
            return comp
        with open(self.merges_path, "r", encoding="utf-8") as f:
            for line in f:
                parsed = parse_merges_line(line)
                if parsed is None:
                    continue
                new_id, left, right = parsed
                comp[new_id] = (left, right)
        return comp

    def _reconstruct_token_bytes(
        self, initial_from_vocab: Dict[int, List[int]], comp: Dict[int, Tuple[int, int]]
    ) -> Dict[int, List[int]]:
        """
        Reconstruct token byte sequences:
        - Start with any explicit token bytes from vocab (covers 0..255 usually)
        - Apply compositions in increasing new_id order (assumes merges written that way)
        - If composition references missing ids, skip that composition.
        """
        token_bytes = dict(initial_from_vocab)  # copy
        # Ensure single-byte tokens exist for 0..255 if not present
        for b in range(256):
            if b not in token_bytes:
                token_bytes[b] = [b]
        # apply compositions by new_id order
        for new_id in sorted(comp.keys()):
            left, right = comp[new_id]
            if left in token_bytes and right in token_bytes:
                token_bytes[new_id] = token_bytes[left] + token_bytes[right]
            else:
                # try to fall back to vocab file if available (maybe some tokens were written there)
                if new_id in initial_from_vocab:
                    token_bytes[new_id] = initial_from_vocab[new_id]
                else:
                    # skip if unresolved
                    continue
        # include any remaining ids present in initial_from_vocab (already there)
        return token_bytes

    def _build_fbmap(self):
        fbmap: Dict[int, List[Tuple[int, List[int]]]] = {}
        for tid, seq in self.token_bytes.items():
            if not seq:
                continue
            fb = seq[0]
            fbmap.setdefault(fb, []).append((tid, seq))
        # sort by descending sequence length so longer matches are tried first
        for fb in fbmap:
            fbmap[fb].sort(key=lambda x: -len(x[1]))
        self._fbmap = fbmap

    def _load_files_and_build(self):
        # load explicit vocab (id->bytes) if present
        initial_vocab = self._load_vocab()
        # load merge compositions
        comp = self._load_merges()
        # reconstruct token byte sequences combining both sources
        tb = self._reconstruct_token_bytes(initial_vocab, comp)
        if not tb:
            raise RuntimeError(
                "Failed to load token bytes from vocab/merges. Check file paths."
            )
        self.token_bytes = tb
        # load or build text->id reverse map
        rev = self._load_revmap()
        if rev:
            # we have textual representations mapping -> id
            self.text_to_id = rev
        else:
            # if no revmap file, build from token_bytes using same repr format as vocab
            self.text_to_id = {}
            for tid, seq in self.token_bytes.items():
                rep = self._bytes_to_repr(seq)
                self.text_to_id[rep] = tid
        # store compositions for potential introspection
        self.compositions = comp
        # build fast first-byte map
        self._build_fbmap()

    # -----------------------
    # Small repr util (must mirror vocab format)
    # -----------------------
    def _bytes_to_repr(self, bs: List[int]) -> str:
        # try utf-8 printable
        try:
            s = bytes(bs).decode("utf-8")
            printable = True
            for ch in s:
                if ord(ch) < 32 and ch not in ("\n", "\t", "\r"):
                    printable = False
                    break
            if printable and len(s) <= 64:
                escaped = (
                    s.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
                )
                return f'"{escaped}"'
        except Exception:
            pass
        return " ".join(f"0x{b:02x}" for b in bs)

    # -----------------------
    # Public API
    # -----------------------
    def encode(self, text: str) -> List[int]:
        """
        Greedy longest-match encode: convert input text to bytes and produce token ids list.
        """
        b = text.encode("utf-8")
        i = 0
        n = len(b)
        out: List[int] = []
        while i < n:
            fb = b[i]
            candidates = self._fbmap.get(fb, [])
            matched = False
            for tid, seq in candidates:
                L = len(seq)
                if i + L <= n and b[i : i + L] == bytes(seq):
                    out.append(tid)
                    i += L
                    matched = True
                    break
            if not matched:
                # fallback: single-byte token id (0..255)
                out.append(b[i])
                i += 1
        return out

    def decode(self, ids: List[int]) -> str:
        """
        Convert token ids back to text string. Attempts UTF-8 decode; falls back to latin-1,
        otherwise returns hex-escaped bytes.
        """
        out_bytes = bytearray()
        for tid in ids:
            seq = self.token_bytes.get(tid)
            if seq is None:
                # unknown id: skip or represent as replacement char (here we skip)
                continue
            out_bytes.extend(seq)
        try:
            return out_bytes.decode("utf-8")
        except Exception:
            try:
                return out_bytes.decode("latin-1")
            except Exception:
                return "".join(f"\\x{b:02x}" for b in out_bytes)


# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    # Adjust paths if your files are elsewhere
    merges = "data/merges.txt"
    revmap = "data/vocab_token_to_id.txt"
    vocab = "data/vocab.txt"

    if not (
        os.path.exists(vocab) and os.path.exists(revmap) and os.path.exists(merges)
    ):
        # it's OK if revmap is missing; Tokenizer will try to build one from vocab.
        missing = [p for p in (vocab, merges) if not os.path.exists(p)]
        if missing:
            print("Warning: missing files:", missing)
            print(
                "Tokenizer requires at least vocab.txt and merges.txt (or full vocab.txt with token bytes)."
            )
    tokenizer = Tokenizer(vocab_path=vocab, revmap_path=revmap, merges_path=merges)

    sample = "the traveler reached the edge of the silent valley as dawn began to rise"
    ids = tokenizer.encode(sample)
    print("Encoded ids (first 120):", ids[:120])
    decoded = tokenizer.decode(ids)
    print("Decoded text (first 200 chars):", decoded[:200])
