"""Trains a byte-level BPE tokenizer on the corpus and saves it as JSON.

Run once to produce tokenizer.json, which tokenizer.load() reads at train and
eval time. Training data is the provided corpus only, as the rules require.

    python build_tokenizer.py --data ../data/train_corpus.txt --vocab_size 4096
"""
import argparse
import heapq
import json
import os
import re
import time
from collections import Counter, defaultdict

# GPT-2 style split: contractions, spaced letters/digits, punctuation, whitespace.
# The trailing "." is a catch-all so every character is covered and encoding is lossless.
DEFAULT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+|."""

ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.json")


def _word_counts(text, pattern):
    # Group the corpus into unique regex chunks so BPE works on weighted words, not raw text.
    chunks = re.findall(pattern, text, flags=re.DOTALL)
    assert "".join(chunks) == text, "pretokenizer dropped characters"
    counts = Counter(chunks)
    words, freqs = [], []
    for chunk, freq in counts.items():
        words.append(list(chunk.encode("utf-8")))
        freqs.append(freq)
    return words, freqs


def train_bpe(text, vocab_size, min_freq, pattern):
    # Learn merges by repeatedly joining the most frequent adjacent id pair.
    words, freqs = _word_counts(text, pattern)

    pair_freq = Counter()
    pair_words = defaultdict(set)
    for idx, seq in enumerate(words):
        f = freqs[idx]
        for pair in zip(seq, seq[1:]):
            pair_freq[pair] += f
            pair_words[pair].add(idx)

    heap = [(-f, p) for p, f in pair_freq.items()]
    heapq.heapify(heap)

    merges = []
    next_id = 256
    while next_id < vocab_size and heap:
        neg_freq, best = heapq.heappop(heap)
        if best not in pair_freq or pair_freq[best] != -neg_freq:
            continue  # stale heap entry, skip
        if -neg_freq < min_freq:
            break
        a, b = best
        new_id = next_id
        next_id += 1
        merges.append([a, b])

        changed = set()
        for idx in list(pair_words[best]):
            seq, f = words[idx], freqs[idx]
            for pair in zip(seq, seq[1:]):
                pair_freq[pair] -= f
                pair_words[pair].discard(idx)
                changed.add(pair)
            merged, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            words[idx] = merged
            for pair in zip(merged, merged[1:]):
                pair_freq[pair] += f
                pair_words[pair].add(idx)
                changed.add(pair)
        for pair in changed:
            if pair_freq.get(pair, 0) > 0:
                heapq.heappush(heap, (-pair_freq[pair], pair))
    return merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--min_freq", type=int, default=2)
    ap.add_argument("--out", default=ARTIFACT)
    args = ap.parse_args()

    text = open(args.data, encoding="utf-8").read()
    t0 = time.time()
    merges = train_bpe(text, args.vocab_size, args.min_freq, DEFAULT_PATTERN)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"pattern": DEFAULT_PATTERN, "merges": merges}, f)
    print(f"trained {len(merges)} merges -> vocab {256 + len(merges)} "
          f"in {time.time() - t0:.0f}s, saved {args.out}")


if __name__ == "__main__":
    main()
