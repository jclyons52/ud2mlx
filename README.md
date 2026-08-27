# ud2mlx — Unsloth-Dynamic GGUF → native MLX pipeline

Reproduce unsloth's dynamic GGUF quants (Qwen3.8-27B / qwen35 arch) as native
MLX models, closing the quality gap vs llama.cpp. Full history and measured
results: `unsloth-mlx-quant.md` (sections 13–16).

## Current status

| Path | Map | PPL (same 32k tokens) | Notes |
|---|---|---:|---|
| GGUF in llama.cpp | Q3_K_XL | 6.896 | reference ceiling |
| GGUF in llama.cpp | Q2_K_XL | 7.180 | reference ceiling |
| **MLX GPTQ-direct, 128×512 Hessians** | Q3_K_XL | **8.090** | `gptq_direct.py` — best MLX Q3; embed/lm_head RTN |
| MLX direct imatrix-weighted | Q3_K_XL | 8.136 | `direct_quantize.py` |
| MLX plain RTN | Q3_K_XL | 8.169 | where we started |
| MLX direct imatrix-weighted | Q2_K_XL | 9.133 | affine grid vs IQ codebooks; gap widens at low bits |
| MLX imatrix-weighted via bf16-grid + convert | Q3_K_XL | 8.399 | convert round-trip destroys low-bit gains; see section 17 |
| MLX GPTQ, 4×512-calib Hessians | Q4 map | 8.788 | rank-deficient Hessian overfit; redo at ≥128×512 pending |
| MLX imatrix-weighted via bf16-grid + convert | Q4_K_M | 7.970 | prior best for the Q4 family (section 16.2) |

## Quick start — build a quant

```bash
# 0. one-time: fp16 base + tokenizer already in ./Qwen3.8-27B
#    imatrix + bit-map source GGUFs already downloaded

# 1. imatrix-weighted grid checkpoint (bf16 intermediate, ~50 GB)
python build_imatrix_quant.py --gguf ./<SOME>-UD-Q3_K_XL.gguf \
    --imatrix ./imatrix_unsloth.gguf --out ./grid-q3

# 2. standard RTN convert over the grid (lossless)
python convert_gguf_to_mlx.py --gguf ./<SOME>-UD-Q3_K_XL.gguf \
    --match-source-quants --hf-path ./grid-q3 --mlx-out mlx-my-q3

# 3. same-token perplexity (apples-to-apples with llama.cpp numbers)
python mlx_seq_ppl.py mlx-my-q3 wikitext-raw-first32k.txt

# 4. llama.cpp side of the comparison
llama-perplexity -m <SOME>.gguf -f wikitext-raw-first32k.txt --chunks 64 -ngl 99
```

## Tooling map

| Script | Purpose |
|---|---|
| `direct_quantize.py` | **preferred**: importance-weighted affine search → final MLX weights directly (no grid, no convert) |
| `convert_gguf_to_mlx.py` | RTN convert; reads per-tensor bits from any qwen35 GGUF |
| `build_imatrix_quant.py` | importance-weighted affine quant → bf16 grid checkpoint (superseded at ≤3 bits by direct emission) |
| `diag_gptq_vs_rtn.py` | tensor-level forensics: per-module RMSE of builds vs bf16 base, imatrix-weighted |
| `gptq_quantize.py` + `capture_hessians.py` | real-Hessian GPTQ scaffold (see below) |
| `mlx_seq_ppl.py` | sequential-window ppl on an MLX model, llama.cpp-compatible math |
| `dump_raw_first32k.py` | writes the canonical 32k-token eval file both runtimes score |
| `dequant_gguf_to_hf.py` | GGUF→bf16 HF checkpoint (all 13 quant types), qwen35 name mapping |
| `unsloth_mlx_quant.py` | static Dynamic-2.0 predicate (superseded by match-source-quants) |
| `make_wikitext_txt.py` | jsonl→txt for llama-perplexity |

## GPTQ status (the next big step)

`gptq_quantize.py` is a validated scaffold: `gptq_rows_full()` implements
paper-accurate sequential GPTQ (verified against closed-form updates on small
problems), but it needs a REAL activation Hessian to beat weighted-RTN.
Next iteration must also emit final MLX weights directly — the bf16-grid +
convert hop destroys low-bit gains (section 17 of unsloth-mlx-quant.md).
Steps when resuming:

1. Recapture Hessians at ≥128×512 calib tokens (`capture_hessians.py
   --n-seq 128 --seq-len 512`) — standard GPTQ practice is 65–131k tokens;
   the previous 2048-token Hessians caused both regressions.
2. Adapt `gptq_run.py` to emit packed codes/scales/biases via
   `direct_quantize.pack_codes`, with damping ∈ {0.01, 0.05}.
3. A/B against direct imatrix-weighted on a holdout panel, then full PPL.

Eval-data files:
- `wikitext-raw-first32k.txt` — first 64×512 tokens of valid split (canonical)
- `wikitext-mlx-sample.txt` — mlx_lm's shuffled sample (legacy)

## Key facts learned (don't re-derive these)

- `mx.quantize` returns `(w_q, scales, biases)` — NOT the old order.
  packed is uint32 words; code for element i is bits `[2i, 2i+bits)` LSB-first.
  scales/biases are float32, shape (O, n_groups).
- `mx.linalg` has `cholesky`, `solve`, `inv` — GPTQ Hessian solves are feasible.
- `mx.save_safetensors` cannot write quantized tensors — only the bf16-grid
  trick works today.
- Checkpoint keys nest LLM weights under `model.language_model.*`;
  imatrix/GGUF maps use bare `model.*`. Always remap when looking up.
- The imatrix `.in_sum2` vector length == weight input dim; divide by
  `.counts` to normalize. No entries for embed/lm_head/norms.
- Build memory: weighted search must chunk rows (~2048) with explicit
  `mx.eval`, or Metal accumulates multi-GB graphs and gets OOM-killed.
- `mlx_lm.perplexity` samples docs randomly (seed 123); llama.cpp slices
  sequential windows. NEVER compare across harnesses — use `mlx_seq_ppl.py`
  + `wikitext-raw-first32k.txt` for both sides.

## Roadmap to closing the gap fully

Ordered by expected gain ÷ effort:

1. **GPTQ with real activation Hessians** (`gptq_quantize.py`) — the
   sequential error-feedback core is written and validated; missing piece
   is per-linear activation capture (H = AᵀA). Expected: the biggest
   remaining win, this is what modern GPTQ quants actually rely on.
   See "GPTQ status" above for exact remaining steps. Medium effort.
2. **Better calibration data** — build our own imatrix from representative
   data (wiki+code+chat) in the same in_sum2 format and compare/merge with
   unsloth's. Low-medium effort, unknown gain.
3. **Group-size 32** for sensitive tensors only (proven tiny win, free to
   combine). Trivial effort.
4. **k-quant codebooks** — requires custom Metal kernels or a dequant-sim
   layer in mlx-lm; only worth it if 1–3 plateau above ~7.3. High effort.

## Cleanup candidates (disk at 92%)

- `Qwen3.8-27B-deq/` (50 GB) — superseded by fp16-path builds
- `mlx-qwen3.8-27b-unsloth/` (17 GB) — double-quantized, superseded by -fp16
- `Qwen3.8-27B-imatrix-grid/` (~50 GB) — regenerable from script
- `mlx-Qwen3.8-27B-UD-Q3_K_XL-g32/` (12 GB) — experiment, kept results only

## GPTQ validation (2026-08-26) — SUPERSEDED, see RESUME-NOTES.md

The in-sample −60% hess-loss did not survive holdout: full-model Q4-GPTQ
measured 8.788 vs imatrix 7.970 (2026-08-27). The 2048-token Hessians are
rank-deficient (I up to 17408); error feedback amplifies damped null-space
noise. The scaffold below is intact; the missing piece is now known:
calibration quantity (≥ n·γ per input dim), damping/rank-truncation, and
per-group scales matching the final quantizer.

`capture_hessians.py` + `gptq_run.py` are now working end-to-end:

- capture: 496/496 weights, ~4 min for 4x512 calib tokens (must mx.eval each
  H increment inside Catcher.__call__ or the lazy graph OOMs; also
  mx.eval() returns None - don't assign it)
- gptq_grid(): per-column scales (group scales break under feedback),
  symmetric grid, global Hinv rows for updates
- test_gptq_real.py: L16 gate_proj, 3-bit: RTN hess-loss 1.24 -> GPTQ 0.50
  (-60%). The remaining gap to llama.cpp is closable.

Gotchas learned:
- np.savez_compressed on 100MB Hessians = minutes per file; use raw .npy
- MLX lazy graphs hold activations across blocks -> swap death without eval
- bf16 arrays need .astype(mx.float32) before np.asarray
