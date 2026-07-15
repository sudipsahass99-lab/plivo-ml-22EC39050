# Run log

Every score below is dev bits per byte from `evaluate.py` on `dev_eval.txt`. Lower is better.

I ran the shipped baseline once at the full 2000 steps to get a reference. The
experiments after that use a 600 step budget so each one finished in about 6 to 8
minutes on CPU, which let me compare ideas quickly and change one thing at a time.
The final run then takes the best configuration back up to the full 2000 steps.

Seed is 1337 everywhere. Unless noted, experiments use batch 16, block 256, warmup 60.

## Reference

| Run | Setup | Params | Steps | Dev bpb |
|----|-------|-------:|------:|--------:|
| Baseline | Shipped code, byte tokenizer, LayerNorm, learned positions, GELU, no tying, constant LR Adam | 1,339,840 | 2000 | 2.3718 |

Notes I made while reading the starter: constant learning rate with no warmup or
decay, no weight decay, no gradient clipping, a flat init for every layer, weights
not tied, and a byte tokenizer that turns every Hindi character into 3 tokens. The
dev set is about 20 percent Hindi, so that last point looked like the biggest lever.

## Experiments

### E2, modern architecture and optimizer, byte tokenizer

Hypothesis: a modern recipe alone should beat the baseline before I touch the tokenizer.

Changed: RMSNorm, rotary positions, SwiGLU, tied embeddings, scaled residual init,
plus AdamW with weight decay, warmup, cosine decay and gradient clipping. Kept the
byte tokenizer so this measures the architecture and optimizer on their own.

Before 2.3718, after 2.1358 (600 steps, 1.58M params).

Concluded: the recipe is worth about 0.24 bpb even at less than a third of the step
budget. Good, but the tokenizer is still the obvious bottleneck.

### E1, BPE tokenizer at vocab 2048

Hypothesis: folding common byte sequences into single tokens gives the model more real
context per step and stops it wasting capacity on UTF-8 continuation bytes.

Changed: swapped the byte tokenizer for a byte level BPE trained on the corpus, vocab 2048.
Architecture stayed at 5 layers, 160 wide.

Before 2.1358, after 1.9839 (600 steps, 1.86M params).

Concluded: the tokenizer swap alone is worth about 0.15 bpb. Clear win, so vocab size
became the next thing to probe.

### E3, BPE at vocab 1024

Hypothesis: if more merges help, fewer merges should hurt in a smooth way.

Changed: vocab down to 1024, same 5 layer 160 wide model.

Before 1.9839, after 2.1617 (600 steps, 1.70M params).

Concluded: this surprised me. Vocab 1024 is basically the same as raw bytes (2.1358),
not a smooth midpoint. My read is that Devanagari needs a lot of merges before its
3 byte characters get compressed at all, so below roughly 2000 merges the Hindi part
of the text is still effectively byte level. That means the gain from BPE is not
linear, and pushing vocab higher should keep helping if I can afford the parameters.

### E4, BPE at vocab 3072, deeper and slightly narrower

Hypothesis: spend the extra embedding cost of a bigger vocab by taking width down a
little and adding a layer, so Hindi compresses more without breaking the 2M cap.

Changed: vocab 3072, 6 layers, 144 wide, 6 heads.

Before 1.9839, after 1.9154 (600 steps, 1.94M params).

Concluded: best result so far. More vocab plus more depth beats wider and shallower,
which lines up with the E3 finding that Hindi coverage is what matters here.

### E5, BPE at vocab 4096, deeper and narrower still

Hypothesis: if 3072 helped, maybe 4096 helps more.

Changed: vocab 4096, 7 layers, 128 wide, 8 heads. This was the ambitious one, pushing
vocab and depth to the edge of the budget and letting width fall to 128.

Before 1.9154, after 1.9361 (600 steps, 1.90M params).

Concluded: it lost. The extra vocab did not pay for the lost width. At 128 wide the
model does not have enough room per token, and the softmax over 4096 classes gets
harder without more capacity behind it. This is the point where the vocab and width
trade stops being worth it, so 3072 with 144 width is the sweet spot.

## Final run

Hypothesis: the E4 configuration at the full step budget is my best submission.

Changed: took E4 (vocab 3072, 6 layers, 144 wide, 6 heads) to 2000 steps with warmup 150.

Before 1.9154 (600 steps), after 1.6923 (2000 steps, 1,937,232 params).

Concluded: this is the checkpoint I am submitting. It is 28.6 percent lower bpb than
the baseline, inside both caps, and the tokenizer round trip is lossless on the corpus,
the dev file, and edge cases like emoji and mixed scripts.

## Summary

| Run | Vocab | Layers | Width | Steps | Dev bpb |
|----|------:|------:|-----:|------:|--------:|
| Baseline | 256 | 4 | 160 | 2000 | 2.3718 |
| E2 | 256 | 5 | 160 | 600 | 2.1358 |
| E3 | 1024 | 5 | 160 | 600 | 2.1617 |
| E1 | 2048 | 5 | 160 | 600 | 1.9839 |
| E4 | 3072 | 6 | 144 | 600 | 1.9154 |
| E5 | 4096 | 7 | 128 | 600 | 1.9361 |
| Final | 3072 | 6 | 144 | 2000 | 1.6923 |
