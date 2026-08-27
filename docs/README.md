# ud2mlx documentation

Reproducing unsloth's dynamic GGUF quantizations as native Apple MLX
models — methodology, pitfalls, and where the work goes next.

## Start here

1. **[Basics: affine vs IQ quantization](01-basics.md)** — the one concept
   that explains every result in this project. Uniform grids vs codebooks,
   why MLX and llama.cpp diverge at ≤3 bits, what imatrix and GPTQ do.
2. **[The pipeline](02-pipeline.md)** — how the tools fit together,
   stage-by-stage costs, the evaluation harness, hardware assumptions.
3. **[Issues encountered](03-issues.md)** — every non-obvious failure mode
   we hit, symptoms and fixes. Check here before debugging a build.
4. **[Roadmap](04-roadmap.md)** — why a gap remains, the four options for
   closing it (affine polish / custom Metal IQ kernels / QAT / ship as-is)
   with expectations and implications for each.

## Quick reference

| bits | MLX best | GGUF ceiling | status |
|---|---:|---:|---|
| 4 (Q4_K_M) | 7.970 | ~7.1–7.3 | practical, small gap |
| 3 (Q3_K_XL) | **8.090** | 6.896 | best native-MLX Q3 |
| 2 (Q2_K_XL) | 9.133 | 7.180 | representation-limited |

Published models: see
[huggingface.co/jclyons52](https://huggingface.co/jclyons52) — model cards
carry per-model limitations.

## In one paragraph

MLX's quantized matmul only understands uniform affine grids
(`w ≈ s·q + b`, group 64). unsloth's low-bit GGUFs use non-linear IQ
codebooks that a uniform grid cannot represent, so a *perfect* affine build
still trails llama.cpp at ≤3 bits (+1.19 @Q3, +1.95 @Q2 measured). Within
the affine format we closes most of the closable distance: reuse unsloth's
bit maps and imatrix, add GPTQ error feedback on real full-rank activation
Hessians (65k calibration tokens), and emit final MLX weights directly —
never through an intermediate dequantized checkpoint, which we measured
destroying 8–29% of the representation at 2–4 bits.
