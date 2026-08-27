# Roadmap: options for closing the remaining gap

Current state (Qwen3.8-27B, wikitext 32k harness):

| bits | MLX best | GGUF (unsloth) | gap |
|---|---:|---:|---:|
| 3 (Q3_K_XL) | **8.090** | 6.896 | +1.19 |
| 2 (Q2_K_XL) | 9.133 | 7.180 | +1.95 |

The remaining gap is dominated by the **representation**: MLX's quantized
matmul supports only uniform affine grids, while unsloth's ≤3-bit GGUFs
use non-linear IQ codebooks (see [basics](01-basics.md)). Search quality
(imatrix weighting, GPTQ, direct emission) is largely tapped out — our Q3
build is within 0.05 of what the affine format can express with current
calibration.

Options below are ordered by effort, with honest expectations and
implications.

## Option A — polish the affine path (low effort, diminishing returns)

Push more search quality into the existing format:

- **Embedding/lm_head Hessians**: derive embed Hessian from token-count
  covariance (exact, cheap — no forward passes needed) and lm_head Hessian
  from the last block's output activations (one extra capture hook).
  Expected: ~0.03–0.05 PPL at Q3.
- **Group size 32** for the most sensitive tensors (out_proj, router):
  doubles scale side-info where it matters. Costs ~3–5% size. Expected:
  ~0.02–0.05.
- **Better calibration text**: wikitext is tiny and old; calibrating on
  the model's real target domain (code + chat) typically buys 0.05–0.15 on
  domain-matched evals — but only helps if you *evaluate* on that domain.
- **Q4-family builds**: the affine penalty is smallest at 4 bits; a
  GPTQ-direct Q4_K_M build is the best quality-per-GB candidate for actual
  use today. (~3h build with existing Hessians — note Hessian capture is
  bit-map independent, reuse it across maps.)

**Implications**: zero new runtime requirements; models stay
`mlx_lm.load`-compatible. Ceiling: maybe 8.0 → ~7.8 at Q3. Cannot reach
parity — the representation is the binding constraint.

## Option B — custom Metal IQ-dequant kernels (the real fix, high effort)

Write MLX custom Metal kernels (or `mx.fast`-style fused ops) implementing
llama.cpp's IQ2/IQ3 dequant: a codebook LUT gather + super-block scale
multiply, fused into the GEMM. Then:

1. Port the codebook tables (constants, copied from llama.cpp's ggml
   headers) into Metal source.
2. Implement a custom `IQQuantizedLinear(nn.Module)` with the same
   `load_weights` contractmlx-lm expects (weights/scales/biases keys or a
   custom packed format + config).
3. Ingest unsloth's GGUF IQ tensors *directly* (they're just bitstreams +
   tables) — no quantization search at all; this is a **conversion**, not
   a requantization, and is information-preserving.

**Expectation**: parity by construction — same codes, same dequant math as
llama.cpp → PPL identical to the GGUF's 6.896/7.180 (up to runtime numerics
in bf16 accumulation).

**Implications**:
- models only load with a companion Python package (your layer class +
  loader shim), not vanilla `mlx_lm.load` — distribution means shipping
  code + weights together
- kernel work is real but bounded: dequant kernels are among the simplest
  Metal shaders; the integration cost is in the GEMV/GEMM plumbing and
  matching MLX's fast-path performance
- need ~5 format variants (IQ2_XXS/XS/S, IQ3_XXS/S) to cover unsloth maps
- if MLX later ships lower-bit formats natively, this becomes dead code —
  watch mlx releases first

## Option C — quantization-aware training (different tradeoff)

Keep affine, recover the gap with training: DWQ-style distillation (student
= quantized model, teacher = fp16 or Q4) or QLoRA on the quantized base
with embedding/lm_head trainable.

**Expectation**: empirically recovers a large fraction of quantization loss
at fixed bits — 8.09 → ~7.3–7.5 plausible at Q3.

**Implications**:
- needs real GPU/compute time; M1 Pro 32 GB can host a 4-bit teacher
  (~15 GB) + 3-bit student (~14 GB) + optimizer state only if LoRA-only
  training — tight, slow (days for meaningful token counts)
- output is *no longer* "unsloth's quant ported": it's a new fine-tune;
  comparisons get murkier and each base-model update resets the work
- needs the training stack (mlx-lm's LoRA trainer) wired to our custom
  quantized checkpoint format

## Option D — accept and ship (what we did)

Publish the best affine builds with honest model cards. At Q4 the practical
gap is small; at Q3 we're the best native-MLX option available. Downstream
users get real memory/speed wins today.

## Recommended sequence

1. **A now**: embed/lm_head Hessians + Q4_K_M GPTQ-direct build (hours).
2. **Prototype B on ONE kernel** (IQ3_XXS, the most common in maps): if a
   parity check vs llama.cpp on a single layer passes, the rest is
   mechanical. Timebox: a weekend. Kill criterion: if fused IQ-GEMV runs
   <2× slower than affine GEMV, the memory-savings win is still worth it;
   if worse, stop.
3. **C only if** A+B plateau and there's appetite for training runs.

## Open questions worth answering first

- What fraction of the gap is really the IQ modules? (Testable: evaluate
  our affine build *with IQ modules' GGUF tensors swapped in* via a hybrid
  loader — isolates representation vs search in one experiment.)
- Does unsloth's bit map itself transfer optimally to affine? Their layer
  selection was tuned for llama.cpp's format sensitivities; a map
  re-derived from *our* per-tensor Hessian-weighted sensitivity could
  shift 0.05–0.1 (cheap to compute from existing Hessians).
- mlx upstream roadmap for sub-4-bit formats — a native IQ format makes
  option B free.
