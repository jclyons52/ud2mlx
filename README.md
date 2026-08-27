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

## Published models

| Model | PPL | HF repo |
|---|---:|---|
| UD-Q3_K_XL GPTQ-direct | **8.090** | [jclyons52/Qwen3.8-27B-UD-Q3_K_XL-MLX-gptq-direct](https://huggingface.co/jclyons52/Qwen3.8-27B-UD-Q3_K_XL-MLX-gptq-direct) |
| UD-Q3_K_XL imatrix-direct | 8.136 | [jclyons52/Qwen3.8-27B-UD-Q3_K_XL-MLX-imatrix-direct](https://huggingface.co/jclyons52/Qwen3.8-27B-UD-Q3_K_XL-MLX-imatrix-direct) |
| UD-Q2_K_XL imatrix-direct | 9.133 | [jclyons52/Qwen3.8-27B-UD-Q2_K_XL-MLX-imatrix-direct](https://huggingface.co/jclyons52/Qwen3.8-27B-UD-Q2_K_XL-MLX-imatrix-direct) |

## Quick start — build a quant


Install: `uv pip install -e .` (provides the `ud2mlx` command).

```bash
# recommended path: GPTQ-direct (best quality)
ud2mlx capture-hessians --seq 128 --out ./hesseans-128x512   # ~65 min
ud2mlx gptq-direct --gguf ./<SOME>-UD-Q3_K_XL.gguf \
    --hesseans ./hesseans-128x512 --out ./mlx-my-q3          # ~75 min

# lighter path: imatrix weighting only, no Hessians
ud2mlx imatrix-direct --gguf ./<SOME>-UD-Q3_K_XL.gguf --out ./mlx-my-q3

# eval (llama.cpp-compatible: 64x512 windows, same tokenizer math)
ud2mlx ppl ./mlx-my-q3 wikitext-raw-first32k.txt

# reference: score the GGUF in llama.cpp with the same file/chunking
llama-perplexity -m <SOME>.gguf -f wikitext-raw-first32k.txt --chunks 64 -ngl 99
```

Full stage-by-stage docs: [docs/](docs/README.md).

## Tooling map

| CLI command | Module | Purpose |
|---|---|---|
| `imatrix-direct` | `direct_quantize.py` | **preferred (no Hessians)**: importance-weighted affine search → final MLX weights directly |
| `gptq-direct` | `gptq_direct.py` | **preferred (best)**: real-Hessian GPTQ → final MLX weights directly |
| `capture-hessians` | `capture_hessians.py` | activation Hessians from the fp16 base |
| `build-grid` | `build_imatrix_quant.py` | legacy: weighted search → bf16 grid checkpoint (superseded at ≤3 bits) |
| `convert` | `convert_gguf_to_mlx.py` | legacy: RTN convert; reads per-tensor bits from any qwen35 GGUF |
| `ppl` | `mlx_seq_ppl.py` | sequential-window ppl, llama.cpp-compatible math |
| `dequant-gguf` | `dequant_gguf_to_hf.py` | GGUF→bf16 HF checkpoint, qwen35 name mapping |
| `prep-eval` | `make_wikitext_txt.py` | jsonl→txt for llama-perplexity |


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
