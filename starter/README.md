# Speedrun submission

A small GPT trained from scratch on the provided English and Hindi corpus. It scores
1.6923 dev bits per byte, down from the baseline 2.3718, inside the 2000 step and
2 million parameter caps on CPU.

## How to reproduce

Build the tokenizer once, then train and score.

```
python build_tokenizer.py --data ../data/train_corpus.txt --vocab_size 3072
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt
```

The default settings in `model.py` and `train.py` already match the final model, so the
train command above needs no extra flags. A full run takes about 24 minutes on a laptop CPU.

## What is here

- `tokenizer.py` byte level BPE with a lossless byte fallback, loaded by train and eval
- `tokenizer.json` the trained merges, read at load time with no internet
- `build_tokenizer.py` trains the BPE on the corpus only
- `model.py` the GPT, with RMSNorm, rotary positions, SwiGLU and tied embeddings
- `train.py` the trainer, AdamW with warmup into cosine decay, gradient clipping
- `evaluate.py` the official scorer, unchanged
- `ckpt.pt` the final checkpoint
- `RUNLOG.md` one entry per run with hypotheses and results
- `NOTES.md` the best configuration and why it works
- `SUMMARY.html` the overview with architecture, results and the human and machine split

The caps and the `evaluate.py` interface are fixed. Everything else was changed to lower the score.
