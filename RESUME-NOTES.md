# RESUME NOTES — ud2mlx session 2026-08-28 (GPTQ-direct wins)

## TL;DR (2026-08-28)

- **GPTQ with real 128×512 Hessians + direct emission is the new best MLX
  Q3: PPL 8.090** (imatrix-direct 8.136, RTN 8.169, GGUF ceiling 6.896).
  `gptq_direct.py`: sequential error feedback, per-GROUP affine fixed
  before feedback (importance-weighted candidate search with margin
  factors), zero re-binning. Hessians: `capture_hessians.py --seq 128`
  → `hesseans-128x512/` (115 GB, keep for re-runs).
- embed_tokens/lm_head lack block-input Hessians → RTN with the same
  affine search (uniform c). If chasing the last 0.05 ppl, derive embedding
  Hessians from token counts and lm_head H from the last block output.
- Build recipe: run `gptq_direct.py --gguf ./Qwen3.8-27B-UD-Q3_K_XL.gguf
  --out ./mlx-...-gptq-direct` (~75 min, 6.6 GB peak RSS). Resume-skip per
  shard works — delete only the shards you want rebuilt.
- Details in `unsloth-mlx-quant.md` §17.4.

---

# RESUME NOTES — ud2mlx session 2026-08-27 (part 2: direct emission)

## TL;DR

- **Root cause of both earlier regressions found: the bf16-grid →
  `mlx_lm.convert` hop is NOT lossless.** Round-trip rel-RMSE: ~0.29 @2-bit,
  ~0.16 @3-bit, ~0.085 @4-bit (the converter discards our per-group
  scale/bias pairs and re-derives its own symmetric min/max scales). At
  ≤3 bits this outweighs the imatrix-weighting gain entirely.
- **New tool `direct_quantize.py`** emits final MLX weights (packed uint32
  codes + bf16 scales/biases) straight from the weighted-affine search —
  no grid, no convert. Codes verified bit-exact by unpacking round-trip.
- **Q3 result: PPL 8.136** (was 8.169 RTN / 8.399 converted-path). Best
  MLX Q3 yet; early-window trajectory best ever seen (w16 6.385).
- **Q2 result (UD-Q2_K_XL map, 2.65 bpw): PPL 9.133 vs GGUF ceiling 7.180.**
  The Q2 gap (+1.95) > Q3 gap (+1.24): at low bits unsloth's non-linear IQ
  codebooks are the remaining structural difference, not search quality.
- The 38.64 "broken" Q3-GPTQ was NOT structurally broken: forensics showed
  no NaNs/shape/recipe anomalies, per-tensor errors only 1.00–1.25× RTN;
  "3.952 bpw / 4.42 avg bits" summary lines are converter boilerplate (a
  healthy imatrix build prints identical values). It's calibration-starved
  error compounding through 64 hybrid layers.

## Results (canonical harness: mlx_seq_ppl.py on wikitext first-32k)

| build | map | PPL |
|---|---|---:|
| GGUF llama.cpp | UD-Q2_K_XL | 7.180 |
| GGUF llama.cpp | UD-Q3_K_XL | 6.896 |
| **MLX GPTQ-direct 128×512** | Q3_K_XL | **8.090** |
| MLX direct imatrix | Q3_K_XL | 8.136 |
| MLX plain RTN | Q3_K_XL | 8.169 |
| MLX direct imatrix | Q2_K_XL | 9.133 |
| MLX grid+convert imatrix | Q3_K_XL | 8.399 |
| MLX GPTQ (4×512 H) | Q4_K_M | 8.788 |
| MLX imatrix grid+convert | Q4_K_M | 7.970 |

Model dirs: `mlx-Qwen3.8-27B-UD-Q{2,3}_K_XL-imatrix-direct/`.
Map source GGUFs in repo root (`UD-Q2_K_XL.gguf` downloaded this session).
Intermediates: `grid-q3-imatrix/` (~50 GB bf16 grid, deletable — direct
path no longer needs grids).

## Gotchas learned this session

- MLX packs codes CONTIGUOUSLY across uint32 words (code i occupies row bits
  [i·bits, i·bits+bits), LSB-first); there are NOT per-word lanes. At
  non-pow2 bits fields cross word boundaries. Scales/biases are bf16 now
  (not fp32 as older notes say), shape (O, I/gs).
- lm_head has NO imatrix entry → uniform weighting; embed_tokens HAS one.
- MLX configs list every quantized module under `quantization` overrides
  ("language_model.model.layers.X...", plus "language_model.lm_head",
  "language_model.model.embed_tokens"); no .bits sidecar tensors on disk.
- hub process names reuse log buffers across restarts — a stale traceback in
  a restarted process's log can be from the previous instance.
- `convert_gguf_to_mlx.py --match-source-quants` quantizes embed/lm_head too;
  weights for those came out of the bf16 base before, now come from the
  searcher (uniform weighting for lm_head).

## RESUME PLAN (priority order)

### A. GPTQ redo with real calibration + direct emission (running start)
Hessians recapturing NOW into `hesseans-128x512/` (128×512 = 65k tokens,
seed default). When done:
1. Extend `gptq_run.py`: after sequential feedback, emit packed codes +
   scales/biases via `direct_quantize.pack_codes` + `transform_key`
   directly into an MLX model dir (no grid!). Inside the loop you may use
   asymmetric affine primitives — MLX kernels accept arbitrary (s,b).
2. Damping sweep {0.01, 0.05}; keep eigen-truncation in reserve if H still
   rank-deficient for I=17408 tensors (n=65k > 17408 → full rank, should be
   fine).
3. Gate on holdout panel (`diag_gptq_vs_rtn.py` extended to score candidates
   against held-out H), then full-PPL A/B vs 8.136.

### B. Sub-Q3 depth exploration (needs decision)
Q2_K_XL-map pipeline works end-to-end; quality limited by affine-vs-IQ at
2-bit. Options in ascending effort:
1. Hybrid map engineering: take the Q2 map but bump the most-sensitive
   IQ2_XXS modules to 3–4 bit to fit ~10 GB budget (cheap, marginal gain).
2. **E8-lattice codebook emulation**: store codebooks as LUT -> but MLX
   affine kernels can't evaluate arbitrary LUTs without custom Metal
   kernels or a dequant-sim layer. This is README roadmap item 4.
3. Accept the plateau: unsloth's sub-3-bit lead comes from i-quants; only
   worth chasing if the deployment needs <11 GB.

### C. Housekeeping (do at next commit)
- Delete `grid-q3-imatrix/` (~50 GB) once A ships.
- Section-17 style doc update for the Q2/GGUF-ceiling numbers (README done).

## Original gotchas (still true)
See git history part 1 of these notes; key ones unchanged: per-shard chunked
`mx.eval`, 15 GB loads look hung, `mx.eval(x)` returns None, checkpoint keys
nest under language_model.*, no comparing ppl across harnesses.

## 2026-08-28: Native IQ kernels in MLX (mlx-kquant adopted)

**Kernel question answered: YES.** `mlx-kquant` (PyPI, MIT, C++/Metal ext for
stock mlx) ships all 19 GGUF codecs (9 IQ incl. IQ1_M + 10 K-quants) with
fused `quantized_matmul` (tensor-core prefill), `dequantize`, `load_gguf`
(zero-copy mmap), mlx_lm loader patch, LoRA support.

Validation performed this session:
- Independently ported all 7 IQ decoders from llama.cpp C to numpy
  (`iq_decode_np.py`) + validated bit-exact vs gguf-py on real tensors.
- `kq.dequantize` fp32 == gguf-py == numpy ports, bit-exact, all 14 types
  present in the Q2_K_XL GGUF.
- `kq.quantized_matmul` == x @ dequant(w).T to bf16 accumulation noise;
  skinny (N=48) paths and `KQuantEmbedding` also verified.

New tooling:
- `gguf_to_kquant.py`: GGUF -> kquant checkpoint (raw block passthrough,
  zero-copy). Builds + loads + runs end to end.
- `run_kq_ppl.py`: ppl eval via patch_mlx_lm_load.
- `iq_metal.py`: hand-rolled mx.fast.metal_kernel IQ decoders (5/7 bit-exact;
  superseded by mlx-kquant, kept as independent reference).

**BLOCKER — conversion semantics, not kernels.** PPL of the kq build is
~1180 (garbage) and, decisively, PPL of bit-exact GGUF-dequantized weights
in plain bf16 mlx_lm is ALSO ~1010. So the GGUF->mlx_lm mapping for this
arch is wrong. Proven findings (all vs local fp16 base):
1. embed/ffn/lm_head/output_norm map correctly (cos 0.96-1.0 after quant noise).
2. ALL linear_attn tensors are transformed in the GGUF:
   - V-head grouped->tiled ROW reorder (see llama.cpp
     conversion/qwen.py `_LinearAttentionVReorderBase`) on in_proj_qkv (v
     segment), in_proj_z, in_proj_a/b, A_log/dt_bias; COLUMN reorder on
     out_proj; conv1d v-channels. Permutation verified exactly on ssm_alpha
     (q8_0): gguf row g = hf row (g%16)*3 + g//16, cos 1.0 per row.
   - ssm_a stores A = -exp(A_log[hf-rows]) (verified max err 3e-4), NOT
     A_log. Invertible: A_log = log(-A).
   - in_proj_a/b rows are additionally PER-ROW RESCALED vs our local base
     (ratios 0.59-1.76) at identical direction (per-row cos 1.0). Either a
     further documented transform or our local base revision differs from
     unsloth's source for these params. UNRESOLVED.
3. Full-attention layers: presumed identity (not yet verified).

Next steps (recommended order):
1. Skip GGUF passthrough. Quantize DIRECTLY from the fp16 HF base with
   kq.quantize (+ its imatrix module) using the unsloth bit-map recipe -
   same "direct" methodology as our affine builds, now with native IQ
   codecs and fused kernels. No conversion-spec reverse engineering.
2. Or finish the passthrough: invert V-reorder (row perms are wire-level
   safe; out_proj columns need dequant->perm->requant via kq.quantize),
   convert A back to A_log, and resolve the in_proj_a/b rescale question
   against the official HF release.
3. Then: 32k PPL vs GGUF ceiling 7.180, tok/s benchmark, oMLX loader shim.
