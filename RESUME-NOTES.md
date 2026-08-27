# RESUME NOTES — ud2mlx GPTQ/v3.0 session (2026-08-27)

## TL;DR

- **GPTQ (real activation Hessians) is currently a WASH-TO-LOSS, not a win.**
  Full-model Q4 build measured **PPL 8.788** vs imatrix-weighted Q4 **7.970**
  and plain-RTN Q3 8.169. Root cause identified: the Hessians were captured on
  only **4×512 = 2048 tokens**, which is rank-deficient for inputs up to
  I=17408 (rank ≤ 2048). GPTQ error feedback then amplifies the damped
  null-space noise → the in-sample "−60% hess-loss" was mostly overfitting.
- **Q3-GPTQ finished 2026-08-27: PPL 38.64 — a broken build**, far worse
  than the expected 8.3–8.8 (and the Q4 8.788). Something in the Q3
  grid build/convert failed silently; needs diagnosis. The MLX output
  `mlx-Qwen3.8-27B-UD-Q3_K_XL-gptq/` + `q3_convert_eval.log` are the only
  record (grid deleted, see D).
- **The proven, shippable v3.0 improvement is the imatrix-weighted Q3 build**
  (Q4 analogue recovered 0.20 ppl: 8.169 → 7.970). It is **NOT built yet for
  the Q3_K_XL map** — that is the top resume task.
- One real bug was found and fixed this session: `gptq_run.py` accepted
  `--gguf` but `build_maps()` silently used the **hardcoded Q4_K_M bit map**.
  Fixed (`build_maps(gguf_path=...)`); the first `grid-gptq` was therefore
  built on the wrong (Q4) map and is preserved as `grid-gptq-q4/`.

## Build / result status

| Model dir | Map | Method | PPL (32k seq) | Size | Notes |
|---|---|---|---:|---:|---|
| `Qwen3.8-27B-UD-Q3_K_XL.gguf` | v3.0 3-bit | llama.cpp | **6.896** | 12.2 GB | reference ceiling |
| `mlx-Qwen3.8-27B-UD-Q3_K_XL` | v3.0 3-bit | RTN | **8.169** | ~11 GB | **shippable v3.0 (current best MLX)** |
| `mlx-Qwen3.8-27B-UD-Q4_K_M` | 2.0 4-bit | RTN | (8.169 is the Q3 num; Q4-RTN same-harness never recorded) | — | |
| `mlx-Qwen3.8-27B-UD-Q4_K_M-imatrix` | 2.0 4-bit | imatrix-weighted | **7.970** | ~15 GB | best MLX so far (Q4 family) |
| `mlx-Qwen3.8-27B-UD-Q4_K_M-gptq` | 2.0 4-bit | **GPTQ (4×512 H)** | **8.788** | 15.2 GB | **regression — do not ship**; kept for reference |
| `mlx-Qwen3.8-27B-UD-Q3_K_XL-gptq` | v3.0 3-bit | **GPTQ (4×512 H)** | **38.644** | 12.4 GB | **broken build** — far worse than expected; do not ship |
| (not built) `mlx-...-Q3_K_XL-imatrix` | v3.0 3-bit | imatrix-weighted | expect ~7.9–8.0 | ~11 GB | **the real v3.0 upgrade** |

Grids (bf16 intermediates): `grid-gptq-q4/` + `grid-gptq-q3/` both complete —
**deleted 2026-08-27** (user-approved; regenerable from a fresh Hessian
capture via `gptq_run.py`). Hessians `hesseans-test/` (117 GB, 4×512, seed
123 — too little calibration data) — **deleted 2026-08-27** (recapture is
minutes, not hours). Diagnostic captures `diag-hess/{A,B}/` (16×512, seeds
777/888, 2 tensors) kept on disk; gitignored.

## What was done this session

1. Audited repo; confirmed last session left `grid-gptq` at 17/18 shards
   (shard 18 = 0 bytes, run killed at the end).
2. Verified the final MLX quantizer semantics: `mx.quantize` "affine" is
   **per-group SYMMETRIC** (`scale = amax/2^bits, bias = -2^bits-1·scale`…
   precisely: 3-bit → `s = amax/4, b = -4s`, 8 codes). Measured the
   re-binning error of per-column-scale grids through this: +7.5% RMSE
   (3-bit) — acceptable, not the main issue.
3. Finished shard 18 of the Q4 grid (0 GPTQ weights = MTP/embed/lm_head
   passthrough — correct). Renamed dir → `grid-gptq-q4/`.
4. **Found + fixed the bits-map wiring bug** (see TL;DR).
5. Built + measured Q4-GPTQ end-to-end: 8.788 (regression, table above).
6. Built the Q3-map GPTQ grid (13/18 at cutoff) with the fixed wiring;
   watcher `/tmp/q3_watch.sh` auto-runs convert+eval when 18/18 land
   (log: `q3_convert_eval.log`).
7. Ran the rank-deficiency diagnostic (`diag_hess.py`, `diag_analyze.py`,
   `diag_analyze.log`) — results below.
8. Q3 grid hit 18/18; the watcher auto-ran convert+eval
   (`q3_convert_eval.log`): **PPL 38.64** — broken build (see table/TL;DR).
9. Committed the session (code fixes, v2 + equiv test, diag scripts/logs,
   this file); deleted `hesseans-test/` + both grids (~221 GB, disk
   90 → 393 GB free); gitignored `debug_*` scratch + `diag-hess/`.

## Diagnostic result (why GPTQ lost) — `diag_analyze.log`

L16 tensors, Q3 bits (2-bit both), H_a = 16×512 seed 777, H_b = 16×512
seed 888 (disjoint = holdout), H_tr = the 4×512 the production build used:

```
gate_proj (I=5120):  imatrix hess-holdout 0.0003 | gptq_Htr 0.0007 (2.3x WORSE) | gptq_Ha 0.0003 (≈imatrix)
down_proj (I=17408): imatrix best; gptq_Ha ≈ imatrix, gptq_Htr worse
```

Interpretation: with 4×512 calib, GPTQ **overfits the noisy Hessian**
(2.3× worse on held-out). With 16×512, GPTQ is **neutral** (≈ imatrix,
not better). The single-tensor in-sample "−60%" never survived holdout.
Note GPTQ's RMSE is ~2× imatrix's — it intentionally spends budget on
Hessian-irrelevant directions; on a rank-deficient H those "irrelevant"
directions include real ones.

## RESUME PLAN (in priority order)

### A. Q3-GPTQ data point — DONE 2026-08-27: **38.64, broken build**
Far worse than the expected 8.3–8.8 (and the Q4 8.788): this is not the
rank-deficiency regression pattern, the Q3 grid/convert is simply wrong
somewhere (the bits-map fix WAS in for this build — see the 4.42-avg-bit
summary in `q3_convert_eval.log` vs the 3.952 the quantizer reported).
Diagnose next: re-capture a few Hessians, rebuild one grid shard, dequant
spot-check against the gguf. `grid-gptq-q3/` is deleted; the MLX output is
kept as the record.

### B. Build the shippable v3.0: imatrix-weighted Q3  (~2–3 h, CPU)
1. `.venv/bin/python build_imatrix_quant.py --out ./grid-q3-imatrix`
   **NOTE: `build_imatrix_quant.py` still hardcodes `GGUF_PATH = Q4_K_M`
   and `--gguf`/`--out` aren't wired for the Q3 map** — either edit the two
   module constants (`GGUF_PATH`, `GRID_DIR`) or add args; bits must come
   from `Qwen3.8-27B-UD-Q3_K_XL.gguf`. (~2 h; per-shard ~5 min.)
2. Convert + eval:
   `convert_gguf_to_mlx.py --gguf ./Qwen3.8-27B-UD-Q3_K_XL.gguf
   --match-source-quants --hf-path ./grid-q3-imatrix --mlx-out
   mlx-Qwen3.8-27B-UD-Q3_K_XL-imatrix` then `mlx_seq_ppl.py ...`.
   Expect ~7.9–8.0 (Q4 analogue gained 0.20). **This is the deliverable**
   for "finishing the v3.0 MLX build" if GPTQ improvements (C) don't beat it.

### C. Make GPTQ actually win (the real research step, ~half day)
In ascending effort:
1. **Recapture full Hessians at 16×512** (8192 tokens, ~16 min):
   `.venv/bin/python capture_hessians.py --n-seq 16 --seq-len 512
   --out ./hesseans-16k` (`hesseans-test/` already deleted 2026-08-27;
   393 GB free as of then — the recapture is affordable). Consider 32×512
   for the 17408-dim tensors (n=16384 ≈ I; rank still < I but ~half).
2. **Tune damping / rank-truncation in `gptq_grid`**: with n < I the
   uniform damp (0.01·mean-eig) lets null-space noise through. Try
   damp ∈ {0.05, 0.1} and/or eigen-decompose H, zero out the bottom
   (1 − n·γ/I) eigenspace, invert the rest. Gate on `diag_analyze.py`
   (extend it: score against H_b; win bar = beat imatrix on holdout hess-loss
   on a panel of ~8 tensors, esp. the 2-bit ones).
3. **Group-scale grid variant**: replace per-column scales with per-64-group
   symmetric `s = amax_group/4` (matches the final quantizer exactly →
   kills the +7.5% re-binning; standard GPTQ formulation). Add as
   `gptq_grid_group()`; A/B via the diag, then full build.
4. Rebuild grid + convert + full PPL. Ship the winner.

### D. Housekeeping (2026-08-27: mostly done)
- **DONE** (user-approved, ahead of C): deleted `grid-gptq-q4/` (52 GB),
  `grid-gptq-q3/` (52 GB), `hesseans-test/` (117 GB) — 221 GB freed
  (disk 90 → 393 GB free). C will rebuild grids from `hesseans-16k`.
- **DONE**: committed `gptq_run.py` (bits-map fix + v2),
  `build_imatrix_quant.py`, README, this file, `diag_*.py`/`.sh` + logs,
  `gptq_run_v1_slow.py`, `test_gptq_v2_equiv.py`; gitignored
  `debug_capture*.py` / `debug_note.py` / `diag-hess/` (files kept on disk).
- **TODO**: append the Q4-GPTQ regression + Q3 broken-build result as
  **section 17** of `unsloth-mlx-quant.md` (README table already updated).

## Gotchas (new, this session)
- `build_maps()` in `build_imatrix_quant.py` hardcodes the Q4_K_M GGUF;
  `gptq_run.py` now passes `gguf_path=args.gguf` — **any new consumer must
  do the same** or it silently quantizes to the wrong bit map.
- mlx "affine" = symmetric per-group grid; per-column-scale grids re-bin
  through convert (+7.5% RMSE @3-bit, measured in `grid-gptq-q4` round-trip).
- 2-bit: `half = 2`, codes −2..2; re-binning fraction similar.
- Q3_K_XL map contains 2-bit tensors (IQ2_* → 2 in MLX) — 11 tensors at 3b,
  most at 2–4b; final Q3 MLX size ~11 GB.
- The fp16 base `./Qwen3.8-27B` is a VL checkpoint (`model.visual.*` present,
  27 visual blocks) — passes through bf16 in all builds; GGUFs are text-only.
  Keep the out-of-band visual in mind for anything beyond perplexity.
- mlx `load()` of a 15 GB model takes several minutes (mmap); `mlx_seq_ppl`
  prints nothing until load finishes — don't mistake it for a hang.
- `mx.eval(x)` returns None; bf16 needs `.astype(mx.float32)` before
  `np.asarray`.
