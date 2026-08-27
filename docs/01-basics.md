# Quantization basics: affine grids vs IQ codebooks

This is the foundational concept behind almost every issue in this project.
Read this first.

## The problem being solved

A 27B-parameter model in bf16 needs ~54 GB of memory. Quantization stores
each weight in fewer bits (2–8 instead of 16) plus some small side data, so
the model fits in RAM and inference runs faster (less memory bandwidth).
The whole game is: **how few bits per weight can we spend while keeping the
model's outputs indistinguishable?**

Every quantization scheme is a pair of functions:

- **quantize**: real weight `w` → integer code `q` (+ side data)
- **dequantize**: code `q` (+ side data) → approximation `ŵ` used by the matmul

The schemes differ in what dequantize can compute.

## Affine quantization (what MLX does)

$$\hat{w} = s \cdot q + b$$

- `q` is an integer in `{0, 1, ..., 2^b - 1}` (b = bits, e.g. 0..3 for 2-bit)
- `s` (scale) and `b` (bias) are fp16 values shared by a **group** of
  consecutive weights (MLX: group size 32 or 64)
- the reconstruction values form a **uniform grid**: evenly spaced, offset

Properties:

- Dequant is one multiply-add per weight → trivially fused into Metal
  matmul kernels. This is why MLX ships it and only it.
- With 2 bits you get exactly 4 reconstruction levels per group, evenly
  spread. Real weight distributions are bell-shaped (most weights near
  zero, a few large outliers) — an even grid spends its levels badly: the
  middle levels are far from where the weights actually are.

## Non-uniform codebooks (what GGUF "IQ" quants do)

llama.cpp's low-bit k-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, ...)
replace the formula with:

$$\hat{w} = \texttt{codebook}[q] \times s_{\text{block}}$$

- the reconstruction levels are **arbitrary, trained/designed values** —
  dense where weights are dense (near zero), sparse in the tails
- IQ2-family codebooks are derived from E8-lattice-like constructions;
  codes index into a shared table
- **super-blocks** (256 weights) carry an extra per-block scale, giving
  effectively ~0.5 bits/weight of additional side information
- some formats encode the *importance* of each weight position into the
  code choice itself (IQ2_XS with imatrix)

The optimal 2-bit scalar quantizer for a Gaussian source is nonuniform —
this is classical rate-distortion theory (Lloyd-Max quantizer). Codebooks
get close to it; uniform grids cannot at low bit counts.

### Rule of thumb

| bits | affine (uniform grid) | codebook (IQ) |
|---|---|---|
| 8, 6, 4 | near-optimal, use it | no advantage |
| 3 | noticeably lossy | meaningfully better |
| 2 | usually destroys the model | still usable |

This single fact explains the central limitation of everything we build:
see [limitations](limitations.md).

## Dynamic / mixed-bit quantization

Not all tensors are equally sensitive. "Dynamic" quants (unsloth UD-*)
allocate bits per tensor: attention outputs and router/norm weights get
more bits (4–8), big MLP matrices get fewer (2–3). The bit allocation is a
*map* — a table of per-tensor bit widths. Our pipeline reuses unsloth's
maps so we compare apples-to-apples against their GGUFs.

## Importance matrices (imatrix)

An importance matrix records, for each *column* of each weight matrix, how
much activation energy flows through it in practice. Columns that matter
get finer quantization treatment (the scale search is weighted so errors on
important columns count more). unsloth publishes imatrix files computed
from a large calibration mixture; we reuse theirs.

## GPTQ (the algorithm, briefly)

GPTQ improves on naive round-to-nearest (RTN) by exploiting the correlation
structure of activations:

1. Feed calibration data through the model; for each linear layer, collect
   `H = Aᵀ A / n` where `A` is the matrix of input activations (this is the
   **Hessian** of the layer-wise reconstruction loss).
2. Quantize columns of the weight matrix one at a time. After quantizing a
   column, distribute its induced error into the *not-yet-quantized*
   columns (weighted by the inverse Hessian), so later columns compensate.
3. Process blocks sequentially through the network so each layer sees
   approximately-correct inputs.

GPTQ needs `H` to be full-rank to behave; with only 2k tokens of
calibration on a 17k-wide matrix it is rank-deficient and the error
feedback amplifies noise instead of compensating (see
[issues #1](issues.md#1-rank-deficient-hessians-the-38-ppl-incident)).

## Perplexity (how we measure)

Perplexity = exp(mean negative log-likelihood of the next token). Lower is
better. We evaluate identically in both runtimes: 32k tokens of
wikitext-2-raw, 64 disjoint 512-token windows, greedy NLL summed —
bit-compatible math with `llama-perplexity -f ... --chunks 64`. See
[harness](pipeline.md#evaluation-harness).

## Further reading

- GPTQ paper: Frantar et al., *"GPTQ: Accurate Post-Training Quantization
  for Generative Pre-trained Transformers"* (arXiv:2210.17323)
- llama.cpp k-quant documentation and the `ggml-ppl` discussions of IQ2/IQ3
  formats (github.com/ggml-org/llama.cpp)
- MLX quantization docs (ml-explore.github.io/mlx → `nn.QuantizedLinear`)
- Rate-distortion basics: Lloyd (1982) *"Least Squares Quantization in
  PCM"* — the Lloyd-Max optimality conditions
- unsloth dynamic quants announcement & methodology (unsloth.ai blog)
