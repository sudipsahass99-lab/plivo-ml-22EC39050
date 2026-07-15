# Notes

My best configuration is a 6 layer, 144 wide, 6 head GPT with a byte level BPE
tokenizer at vocab 3072, trained for 2000 steps and scoring 1.6923 dev bpb against
the baseline 2.3718. The tokenizer is the largest reason it works, because the corpus
is about a fifth Hindi and a byte tokenizer spends 3 tokens on every Devanagari
character, so BPE gives the model far more real context per step. Vocab 3072 is a
deliberate balance, since a smaller vocab barely compresses Hindi and a larger one
forces the model too narrow to stay under the 2M parameter cap. The architecture uses
RMSNorm, rotary positions, SwiGLU and tied input and output embeddings, which are
cheap in parameters and free up budget for depth. Training uses AdamW with decoupled
weight decay, a short warmup into cosine decay, and gradient clipping, all of which
matter a lot when there are only 2000 steps to work with. Scaled residual init keeps
the deeper stack stable from the first step. Everything is pure PyTorch on CPU and
the tokenizer round trip is lossless, so the bits per byte score stays meaningful.
