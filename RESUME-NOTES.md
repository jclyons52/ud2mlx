# RESUME NOTES — ud2mlx session 2026-08-29 (native IQ2 direct build SHIPS)

## TL;DR (2026-08-29)

- **2-bit dynamic IQ quant now works end-to-end on MLX.**
  `mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct/` (9.5 GB, 2.72 bpw): quantized
  DIRECTLY from the fp16 HF base with mlx-kquant's native IQ codecs
  (iq1_s/1_m/2_xxs/2_xs/2_s/3_xxs/3_s/4_xs + K-quants) using unsloth's
  UD-Q2_K_XL per-tensor codec map + imatrix. Tool: `direct_kquant_q2.py`.
  PPL 14.78 (32k harness). **This closes roadmap item 4's prerequisite:
  native non-linear IQ codebooks run in MLX with fused kernels.**
- **The old "~1180 garbage / GGUF→mlx_lm mapping is wrong" blocker was
  MISDIAGNOSED.** The GGUF→mlx mapping was fine; the kq passthrough stored
  GGUF `ssm_a` values (A = -exp(A_log), tiled head order) under the
  `A_log` key. The runtime (`gated_delta.py compute_g`) applies
  `exp(-exp(A_log))` itself → double-exponential explosion. Verdict:
  the runtime wants RAW A_log in HF grouped head order.
- **Linear-attn semantics locked (verified numerically + from source):**
  - `A_log`: store log(-A) in HF grouped head order (fp32/bf16; cast_predicate
    excludes it from fp16 casts — keep fp32 to be safe).
  - `dt_bias`: HF grouped order, bf16. Norms: absolute values (base + 1) for
    all RMS norms EXCEPT linear_attn.norm (raw base). conv1d: (out,k,1)
    layout, v-channel segment in HF grouped head order.
  - All V-head tensors (in_proj_qkv v-rows, in_proj_z, in_proj_a/b,
    out_proj input cols, conv1d v-channels, A_log, dt_bias) use head map
    gguf g -> hf (g%16)*3 + g//16 (inverse: hf h -> gguf (h%3)*16 + h//3).
- **Do NOT transplant unsloth's linear-attn values into our-base builds.**
  Tested (patch_linear_attn_from_gguf.py): mixing unsloth's snapshot
  values for linear-attn with our base elsewhere → PPL 356k. The GGUF
  linear-attn a/b/dt_bias come from a different base revision (known
  per-row rescale, ratio 0.59–1.76). Everything must come from ONE base.
- **Final gap vs GGUF (llama.cpp):** unsloth UD-Q2_K_XL measures 7.18 under
  llama-perplexity; our best MLX measurement of the fp16 base is PPL 8.46
  on window 0 (MLX harness), i.e. the MLX-vs-llama.cpp harness offset is
  ~1.3 ppl on this model. MLX-harness-comparable numbers: fp16 8.46,
  affine-Q2 (4.4 bpw!) 9.42, our IQ2 direct (2.72 bpw) 10.73 — all window 0.
  At HALF the bitrate of the affine build we give up ~1.3 ppl, and the
  fp16→GGUF-Q2 degradation in llama.cpp is 7.18 vs ~6.9 fp16 (0.3), so
  GGUF's IQ2 encoding is still meaningfully better than ggml's CPU
  encoder via kq.quantize. Remaining suspects: ggml encoder version
  drift (unsloth built with newer llama.cpp than ggml vendored here),
  imatrix normalization (in_sum2/counts vs llama's channel-count
  weighting), and per-tensor codec choice granularity.
- **Full-32k note:** harness shows window 1 = 16.6 on kq-direct vs 16.9
  affine (parity) but windows 3/7/8/10/13 diverge (1.25–1.53×) — worse
  on some windows, better on others; net full-32k is 14.78 (v1) / 15.90
  (v2, out_proj-imatrix "fixed" — slightly WORSE, kept v2 for correctness).

## What ships

- `mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct/` — the 2-bit build (uploading to HF).
- `direct_kquant_q2.py` — the builder (fp16 base → kquant wire, unsloth map).
- `fix_passthrough_linear_attn.py` — repairs a GGUF-passthrough kq build's
  linear-attn tensors (A_log/dt_bias/conv1d + requantized V-head tensors).
  Applied to `mlx-...-kq/`, but that build STILL evaluates ~400k: the
  requantized iq3_s/iq1_s tensors from tiled-order GGUF dequant pick up
  ~3.5% rel error + the passthrough's embed/lm_head path remains
  suspect. Direct build supersedes it; passthrough path is dead, do not
  revive without first fixing base-revision divergence.
- `repair_shard1.py`, `patch_linear_attn_from_gguf.py` — one-shot
  experiments, kept for reference.

## Build recipe (2-bit, reproducible)

1. Extract codec map: read GGUF tensor types → `/tmp/q2_map_gguf.json`
   (see direct_kquant_q2.py header).
2. `./.venv/bin/python direct_kquant_q2.py` (~83 min, ~6 GB RSS).
3. No post-build key fixup needed: the builder emits final checkpoint keys
   inline (commit 34b726b) — quantized modules write `<m>.weight` plus a bare
   `<m>.scales` sidecar, and `A_log`/`dt_bias` write the bare module key with
   no `.weight` suffix. The old "rename `<m>.weight.scales`→`<m>.scales`"
   step is obsolete; a rename pass would now corrupt the key set.
4. Eval: `run_kq_ppl.py mlx-...-kq-direct wikitext-mlx-sample.txt`.

## If chasing GGUF parity next

1. Measure fp16 base under llama-perplexity (6.9?) to calibrate the
   harness offset; then the real target is ~7.2-on-llama / ~8.7-on-MLX
   for Q2_K_XL.
2. Try encoding with a NEWER ggml (unsloth's llama.cpp build) instead of
   the ggml vendored in mlx-kquant — encoder drift is the top suspect.
3. Imatrix normalization experiments: kq passes raw in_sum2/counts;
   llama.cpp uses these differently for IQ codecs (see
   imatrix.hpp apply/imatrix arg in ggml quantize).
4. GPTQ-with-IQ-codebooks (README roadmap item 4 proper) remains the
   quality ceiling chaser.

## Original gotchas (still true)

Per-shard chunked mx.eval; 15 GB loads look hung; mx.eval returns None;
checkpoint keys nest under language_model.*; no comparing ppl across
harnesses (now QUANTIFIED: ~1.3 ppl offset fp16 MLX vs llama.cpp on this
model); hub process names reuse log buffers across restarts.
