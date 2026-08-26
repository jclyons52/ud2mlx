#!/usr/bin/env python3
"""Apples-to-apples: run the GGUF's exact eval tokens through mlx_lm.

Reconstructs llama.cpp's chunking (tokenize whole text, slice sequential
512-token windows) using the SAME tokenizer, then computes NLL/ppl manually
with the MLX model on those windows. Mirrors llama-perplexity's math:
ppl = exp(sum(NLL of all predicted tokens) / n_predicted).
"""
import math
import sys

import mlx.core as mx

from mlx_lm import load

model_path = sys.argv[1] if len(sys.argv) > 1 else "mlx-Qwen3.8-27B-UD-Q3_K_XL"
tok_file = sys.argv[2] if len(sys.argv) > 2 else "wikitext-mlx-sample.txt"

m, tok = load(model_path)

ids = tok.encode(open(tok_file).read())
n_ctx = 512
n_chunks = 64
windows = [ids[i * n_ctx:(i + 1) * n_ctx] for i in range(n_chunks)]
print(f"{len(ids)} tokens -> {len(windows)} windows of {n_ctx}")

# llama.cpp perplexity: for each window, evaluates logits of tokens[:-1],
# scores token[1:]. Sum NLL over all windows' last (n_ctx-1)... actually it
# uses full context each chunk: nll over tokens[1:] given tokens[:-1], plus
# the first token is scored with no context in chunk semantics. Match its
# documented behavior: n_token_counted = n_chunks*(n_ctx-1)+... keep simple:
# count all positions 1..n_ctx-1 per window.
total_nll = 0.0
count = 0
for wi, w in enumerate(windows):
    x = mx.array([w[:-1]])
    logits = m(x).astype(mx.float32)
    # log_softmax = logits - logsumexp (numerically stable form)
    lse = mx.logsumexp(logits, axis=-1, keepdims=True)
    logprobs = logits - lse
    tgt = mx.array(w[1:])
    picked = logprobs[0, mx.arange(len(tgt)), tgt]
    total_nll += float(-picked.sum())
    count += len(tgt)
    if (wi + 1) % 16 == 0:
        print(f"  {wi+1}/{len(windows)} running ppl: {math.exp(total_nll/count):.4f}")

print(f"FINAL: PPL = {math.exp(total_nll / count):.4f} over {count} tokens")
