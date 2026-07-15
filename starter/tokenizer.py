"""Byte-level BPE tokenizer with a raw-byte fallback.

Every byte 0-255 is a base token, so any UTF-8 text encodes and decode(encode(x))
returns x exactly. load() reads tokenizer.json (produced by build_tokenizer.py)
from next to this file; if it is missing it falls back to a plain byte tokenizer
so evaluate.py always keeps working.
"""
import json
import os
import re

ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.json")


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "byte"}, f)


class BPETokenizer:
    def __init__(self, merges, pattern):
        self._pat = re.compile(pattern, flags=re.DOTALL)
        self._vocab = {i: bytes([i]) for i in range(256)}
        self._rank = {}
        for rank, (a, b) in enumerate(merges):
            new_id = 256 + rank
            self._vocab[new_id] = self._vocab[a] + self._vocab[b]
            self._rank[(a, b)] = new_id
        self.vocab_size = 256 + len(merges)
        self._cache = {}

    def _merge(self, ids):
        # Repeatedly apply the earliest-learned mergeable pair until none remain.
        while len(ids) >= 2:
            best_pair, best_id = None, None
            for pair in zip(ids, ids[1:]):
                nid = self._rank.get(pair)
                if nid is not None and (best_id is None or nid < best_id):
                    best_pair, best_id = pair, nid
            if best_pair is None:
                break
            a, b = best_pair
            merged, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(best_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text):
        out = []
        for chunk in self._pat.findall(text):
            data = chunk.encode("utf-8")
            ids = self._cache.get(data)
            if ids is None:
                ids = self._merge(list(data))
                self._cache[data] = ids
            out.extend(ids)
        return out

    def decode(self, ids):
        return b"".join(self._vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        merges = [None] * (self.vocab_size - 256)
        for (a, b), new_id in self._rank.items():
            merges[new_id - 256] = [a, b]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"pattern": self._pat.pattern, "merges": merges}, f)


def load(path=None):
    """Return the tokenizer used by train.py and evaluate.py."""
    path = path or ARTIFACT
    if not os.path.exists(path):
        return ByteTokenizer()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("type") == "byte":
        return ByteTokenizer()
    return BPETokenizer(data["merges"], data["pattern"])
