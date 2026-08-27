# Issues encountered (and their resolutions)

Every non-obvious failure mode hit while building this pipeline, what it
looked like, and what actually fixed it. If a build misbehaves, check here
first.

## 1. Rank-deficient Hessians: the "38 PPL" incident

**Symptom.** First GPTQ build (Q3) evaluated at PPL 38.6 — 30 points worse
than plain RTN (8.17). In-sample tensor diagnostics looked *fine*: per-tensor
weighted RMSE only 1.00–1.25× RTN, no NaNs, correct shapes/recipe.

**Cause.** Hessians were captured on 4×512 = 2048 tokens. The widest layer
input is I=17408 → H = AᵀA/n has rank ≤ 2048 (≪ 17408). GPTQ's error
feedback divides by (damped) diagonal entries of H⁻¹; in the ~15k
null-space directions the damped inverse amplifies quantization noise
instead of compensating. Each layer fed slightly noisier inputs to the next
of 64 layers, compounding multiplicatively. The in-sample metrics couldn't
see it because the corruption lives exactly in the directions the in-sample
loss ignores (overfitting).

**Fix.** Recapture at 128×512 = 65,536 tokens (full rank for every layer,
no damping dilemma). Result: 38.64 → 8.090.

**Lesson.** Hessian calibration tokens must exceed every layer's input
dim; 65k also matches standard GPTQ practice (128–256 sequences × 2048
tokens ≈ 65–131k for Llama-class models).

## 2. The convert round-trip is NOT lossless

**Symptom.** Importance-weighted Q3 built via the bf16-grid + convert path
scored *worse* (8.399) than plain RTN (8.169) despite better weights, and
the weighted Q4 analog recovered nothing.

**Cause.** The pipeline was: weighted search → dequantize to a bf16 "grid"
checkpoint → `mlx_lm.convert` re-quantizes. Convert discards our per-group
(scale,bias) pairs and re-derives its own symmetric min/max scales.
Measured round-trip rel-RMSE: **~0.29 @2-bit, ~0.16 @3-bit, ~0.085
@4-bit**. At ≤3 bits this dwarfs any weighting gain; the search's carefully
chosen asymmetric scales get snapped back to a coarser grid.

**Fix.** `direct_quantize.py` / `gptq_direct.py`: never dequantize to an
intermediate. Emit packed uint32 codes + bf16 scales/biases directly from
the search/feedback pass, and generate config.json to match. The emitted
representation *is* the representation that scored well in-process.

**Lesson.** Any intermediate serialization must preserve the exact
(scale, bias) per group; "temporarily dequantize" is a silent quality
destroyer at low bits.

## 3. Convert boilerplate metrics are noise

`mlx_lm.convert` prints "Quantized model with X bits per weight" and
summary lines compute a different "avg bits" than our own accounting
(e.g. 3.952 vs 4.42). Both are boilerplate over slightly different tensor
sets (embedding handling, non-quantized bf16 pass-throughs). Don't chase
discrepancies here — validate builds by loading and evaluating, not by
reading converter stdout.

## 4. Sequential-window PPL drift

The 64 eval windows are sequential wikitext; later windows are harder, so
running PPL climbs (e.g. 6.41 → 8.09 across windows for our best Q3; RTN
climbs 8.17-ish flat, broken GPTQ climbed 34→27→34→39 chaotically).
Implications:

- Only compare FINAL numbers (all 64 windows).
- Early-window trajectory is a diagnostic: healthy builds start *well*
  below their final (harder-data) PPL; chaotic non-monotone climbs signal
  a broken build.
- Never compare partial-window numbers across runs or harnesses.

## 5. Dual processes / shared output dirs

Two builders writing the same `--out` dir "succeed" individually while
racing shard writes → silent shard corruption. Also two fp16-model jobs
concurrently = swap death on 32 GB machines.

**Rules:** one heavy job at a time; when resuming a build, delete exactly
the shards you want rebuilt (resume logic skips files that exist and are
non-empty); verify `ps` for stale wrappers before launching (a killed
shell wrapper does not always mean the python child died — check the
child's pid).

## 6. MLX lazy-graph and dtype gotchas (implementation-level)

- `mx.eval(x)` returns None — assigning it silently drops your array.
- MLX lazy graphs hold activations across blocks → memory explodes unless
  you `mx.eval` inside the loop (`capture_hessians.py` evaluates each H
  increment inside `Catcher.__call__`).
- bf16 → numpy requires `.astype(mx.float32)` before `np.asarray`.
- `np.savez_compressed` on ~100 MB Hessians takes minutes per file; use
  raw `.npy`.
- Scales/biases are stored bf16 (matches mlx runtime); codes pack
  LSB-first, contiguous, into uint32 — verified by unpack round-trip
  (bit-exact assertion in the writer tests).

## 7. Embedding and lm_head quantization edges

- Embedding modules in MLX pack differently (bits spread across the vocab
  dimension, `ceil(V·b/32)` words per row); a config that claims bits the
  packed width doesn't match fails at load with shape errors like
  `Expected shape (V, 640)... received (V, 320)`.
- The GGUF map may encode token_embd/output at bits that differ between
  maps (e.g. lm_head 5b in Q2 vs 4b in Q3 builds) — always regenerate
  config from the *same* map used for the build.
- Modules without block-input Hessians (embed, lm_head) use RTN fallback
  with the same affine search; config must include them as quantized if
  they were quantized, or mlx-lm's strict load will demand missing
  scales/biases.

## 8. HF/GGUF naming mismatches

GGUF tensor names (qwen35 arch: `blk.N.*`) → HF names
(`model.language_model.layers.N.*`) → MLX checkpoint names
(`language_model.model.layers.N.*`, note the nested language_model+model).
Every conversion step needs an explicit map; lookup bugs manifest as
mysteriously-passed-through tensors (watch for `NOTE ... passthrough`
lines — a healthy Q3 build quantizes exactly 498 modules; 476 or 499 means
a mapping bug).

## 9. Disk budget

Working set at full tilt: fp16 base 54 GB + Hessians 115 GB + two model
builds 28 GB + imatrix/bits GGUFs 27 GB ≈ 225 GB. Capture no longer
needed? `hesseans-128x512/` can be deleted and recaptured in ~65 min when
required. Grid checkpoints (~50 GB) are obsolete — direct emission doesn't
use them.
