# The ud2mlx pipeline

How the tools fit together, what each stage produces, and what it costs to
run. Command examples use the `ud2mlx` CLI (see repo root README).

## Big picture

```
 unsloth GGUF (bit map + imatrix)          fp16 base checkpoint
        │                                        │
        ▼                                        ▼
 ┌──────────────┐   bits/imp maps   ┌─────────────────────────┐
 │ build_maps() │──────────────────▶│  quantizer search       │
 └──────────────┘                   │  (affine, group 64)     │
                                    └───────────┬─────────────┘
 activation Hessians (optional)                 │
        │                                       ▼
 ┌──────┴───────┐                    ┌─────────────────────┐
 │ capture-     │───────────────────▶│  GPTQ error         │
 │ hessians     │                    │  feedback (optional)│
 └──────────────┘                    └──────────┬──────────┘
                                                │ packed codes + scales/biases
                                                ▼
                                     ┌─────────────────────┐
                                     │ final MLX model dir │
                                     │ (loads in mlx-lm)   │
                                     └──────────┬──────────┘
                                                ▼
                                     ┌─────────────────────┐
                                     │ ppl (eval harness)  │
                                     └─────────────────────┘
```

The two production paths differ only in whether step "GPTQ error feedback"
runs:

| path | weighting | feedback | Q3 PPL | command |
|---|---|---|---:|---|
| imatrix-direct | unsloth imatrix | no | 8.136 | `ud2mlx imatrix-direct` |
| gptq-direct | unsloth imatrix + Hessians | yes | 8.090 | `ud2mlx capture-hessians` then `ud2mlx gptq-direct` |

## Stage 0: prerequisites (one-time)

- **fp16 base**: `./Qwen3.8-27B/` — HF-format checkpoint, the quantization
  source of truth. 54 GB.
- **bits-map GGUF**: e.g. `Qwen3.8-27B-UD-Q3_K_XL.gguf` (unsloth). Only its
  per-tensor quant types are read (via `map_name` in
  `dequant_gguf_to_hf.py`'s qwen35 name mapping and
  `convert_gguf_to_mlx.GGUF_TYPE_BITS`).
- **imatrix GGUF**: `imatrix_unsloth.gguf` — per-column activation energies.
- **eval data**: `ud2mlx prep-eval` produces `wikitext-raw-first32k.txt`
  (wikitext-2-train-raw concatenated, first 32,768 tokens by the reference
  tokenizer, no shuffle).

## Stage 1: Hessian capture (`ud2mlx capture-hessians`)

`capture_hessians.py` loads the fp16 model, streams calibration tokens
(wikitext, 512-token sequences), and accumulates `H = AᵀA / n` per linear
input using a Catcher module-wrapper (replaces each Linear's forward to
record inputs block-by-block). Files land in `--out`
(default `hesseans-128x512/`) as `H__<module path with dots→__>.npy`.

- `--seq N` = number of 512-token sequences. **Use 128** (65,536 tokens).
  At 16 sequences the Hessians are rank-deficient and GPTQ backfires —
  see [issues #1](issues.md).
- Cost: ~65 min, ~30 GB RAM streaming the 54 GB fp16 model, ~115 GB disk
  (the down_proj Hessians are 17408² fp32 ≈ 1.2 GB each ×64 layers).
- Storage note: raw `.npy`, never `savez_compressed` (compression turned
  minutes-per-file).

## Stage 2a: GPTQ-direct build (`ud2mlx gptq-direct`)

`gptq_direct.py` is the recommended builder:

1. Reads the bit map and imatrix from the GGUFs (`build_maps`).
2. For each tensor of the fp16 base (shard-by-shard, resume-safe —
   finished shards are skipped, so delete only the shards you want redone):
   - load `H` for the module; damp `H += λ·tr(H)/I·I` (λ=0.01 default)
   - Cholesky-based inverse Hessian on the CPU stream
   - **per-group affine parameter search** *before* feedback: candidate
     (scale,bias) families (asymmetric min/max with margin factors,
     symmetric max·2/qmax), scored by importance-weighted expected error;
     margin factors >1 give headroom so GPTQ's later error feedback can't
     push weights outside the representable grid
   - sequential column sweep with error feedback (E·Hinv correction into
     future columns and remaining rows)
   - emit packed uint32 codes (LSB-first, contiguous) + bf16 scales/biases
3. Writes `config.json` with per-module quantization overrides matching the
   emitted layout, plus tokenizer/chat-template files.

Modules without a Hessian (embed_tokens, lm_head) fall back to **RTN with
the same affine search** and uniform importance — the config stays honest
(these modules are quantized, just without feedback).

- Cost: ~75 min, peak 6.6 GB RSS, output ~14 GB for Q3_K_XL.
- The emitted weights are *exactly* what the feedback pass computed — zero
  re-binning. This is the whole point; see [issues #2](issues.md).

## Stage 2b: imatrix-direct build (`ud2mlx imatrix-direct`)

Same affine search, no Hessians, no feedback. Faster (~35 min), slightly
worse (8.136 vs 8.090 at Q3). Use when you don't have/want Hessians.

## Legacy paths (kept for reference)

- `ud2mlx build-grid`: importance-weighted search → a *bf16 grid*
  checkpoint (dequantized weights, ~50 GB), then `ud2mlx convert`
  re-quantizes it with mlx_lm.convert. **This path loses** — the convert
  hop re-derives its own symmetric scales and destroys the low-bit gains
  (see [issues #2](issues.md)). Kept only to document why direct emission
  exists.
- `ud2mlx dequant-gguf`: GGUF → HF bf16 checkpoint (used early on to build
  fp16 comparators from GGUFs).

## Evaluation harness (`ud2mlx ppl`)

`mlx_seq_ppl.py <model> <text-file>`:

- loads via `mlx_lm.load`, chunks the token file into 64 × 512-token
  windows, computes NLL greedily, prints running PPL every 16 windows plus
  a `FINAL:` line
- deliberately mirrors `llama-perplexity -f file --chunks 64` math so GGUF
  and MLX numbers are directly comparable — **do not** compare against
  other harnesses (different tokenization/windowing changes PPL by ±0.3)
- the 64 windows are sequential wikitext, so difficulty drifts; compare
  FINAL numbers only, but early-window trajectories are useful diagnostics
  (see issues #4)

Reference numbers (same 32k harness, Qwen3.8-27B):

| build | PPL |
|---|---:|
| GGUF UD-Q2_K_XL (llama.cpp) | 7.180 |
| GGUF UD-Q3_K_XL (llama.cpp) | 6.896 |
| MLX GPTQ-direct 128×512 | **8.090** |
| MLX imatrix-direct | 8.136 |
| MLX plain RTN | 8.169 |
| MLX grid+convert imatrix | 8.399 |
| MLX imatrix-direct (Q2 map) | 9.133 |

## Hardware assumptions

Developed on M1 Pro 32 GB (unified memory). The fp16 model does NOT fit
(54 GB) — capture streams it and relies on macOS swap tolerance; GPTQ
builds read the fp16 shards lazily and stay ≤7 GB. Running capture and a
build concurrently is a recipe for swap death — serialize heavy jobs.
