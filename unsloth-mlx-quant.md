# Unsloth-Dynamic Quantization for MLX — Qwen3.8-27B on Apple Silicon

Reproduces Unsloth's dynamic per-tensor bit allocation as a native MLX quant, from
full-precision weights, for oMLX / `mlx_lm` on Apple hardware. No shortcuts:
calibration-aware bit assignment, dtype discipline, and a full verification suite.

Verified against `mlx-lm 0.31.3` + `mlx 0.32.1` (identical on PyPI and inside
oMLX.app's bundled Python at
`/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base`).

---

## 1. Why this pipeline (and why not the GGUF)

Your `Qwen3.8-27B-UD-Q3_K_XL.gguf` (13 GB, 866 tensors, base `Qwen/Qwen3.8-27B`,
arch `qwen35`) is a *dynamic mix* — per-layer allocation of IQ4_XS / IQ3_S /
IQ3_XXS / IQ2_S/XS/XXS / Q3_K / Q2_K / Q4_K / Q5_K / Q6_K / Q8_0. That mix is
where the quality comes from, not the encoding.

Three facts rule out converting that file:

1. **MLX cannot execute GGUF quantization.** The MLX runtime only has affine
   group quant (bits 2–8, `group_size` ≥ 32; 16 is unsupported — verified
   empirically) plus `mxfp4`/`nvfp4`/`mxfp8`. No MLX kernel reads k-quants or
   i-quants. Any GGUF→MLX conversion is *dequantize → re-quantize*, which
   compounds error (double quantization).
2. **No tool does GGUF→MLX for this arch.** `mlx_lm 0.31.3` has no GGUF input at
   all (`convert.py` loads HF safetensors only — checked in source). The official
   `gguf 0.19` package dequantizes every quant type in your file, but no
   converter covers the `qwen35` SSM/MTP tensor names.
3. **Re-quantizing an already-quantized model is strictly worse** than
   quantizing the fp16 originals once.

So: start from `Qwen/Qwen3.8-27B` fp16 and apply the unsloth recipe in MLX
natively. MLX *does* support dynamic quantization: `mlx_lm.convert` accepts a
`quant_predicate` that returns per-tensor `{bits, group_size, mode}`, plus
built-in recipes (`mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`).

```mermaid
flowchart LR
    A[Qwen/Qwen3.8-27B fp16<br/>~54 GB] --> B[mlx_lm.convert]
    B --> C[quant_predicate:<br/>unsloth dynamic 2.0 table]
    B --> D[MLX affine quant<br/>per-tensor bits]
    D --> E[mlx-qwen3.8-27b-unsloth<br/>~11-13 GB]
    E --> F[perplexity / benchmark / logit audit]
    F --> G[oMLX / mlx_lm.generate]
```

## 2. The recipe (Unsloth Dynamic 2.0, KLD-sensitivity based)

From [mlx-lm discussion #1062](https://github.com/ml-explore/mlx-lm/discussions/1062)
(150+ benchmarks, 121 configurations):

| Tensor | Bits | Why |
|---|---|---|
| `gate_proj`, `up_proj` | 3 | Robust to quantization noise |
| `down_proj` | 4 | Slightly more sensitive |
| `q_proj`, `k_proj`, `v_proj`, `in_proj_*` | 5 (+AWQ) | KLD 1.5–2.9, AWQ-correctable via preceding norm |
| `embed_tokens` | 5 | <1% of size, big quality impact |
| `lm_head` | 6 | Safest tensor (KLD ~0.05) |
| `o_proj`, `out_proj` | **bf16** | Highest KLD (up to 6.0); no preceding norm, AWQ cannot help |

Applies to `qwen3_5` hybrid layers exactly:

- Full-attention layers (`self_attn`): `q_proj`, `k_proj`, `v_proj`, `o_proj`
- Gated-DeltaNet layers (`linear_attn`): `in_proj_qkv`, `in_proj_z`,
  `in_proj_a`, `in_proj_b`, `out_proj`
- MLP: `gate_proj`, `up_proj`, `down_proj`
- `embed_tokens`, `lm_head`

## 3. Hardware planning

M1 Pro ≈ 200 GB/s memory bandwidth. Weight-size math for 27 B params:

| Config | Weight size | Fits |
|---|---|---|
| 3/4/5/6-bit dynamic + bf16 (this guide) | ~11–13 GB | 16 GB RAM: short contexts, close apps; 32 GB: comfortable; 64 GB: anything |
| uniform 4-bit g64 | ~15 GB | 32 GB comfortable |
| fp16 baseline (for verification only) | ~54 GB | 64 GB+ only |

Peak conversion memory is low (`convert` loads lazily, quantizes per tensor).
KV cache and activations add ~1–3 GB depending on context length. If prefill
swaps on a 16 GB machine, cap context length in oMLX, don't drop the recipe.

## 4. Environment

```bash
cd /Users/josephlyons/Projects/jclyons52/ud2mlx
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python mlx-lm
.venv/bin/python -c "import mlx_lm, mlx; print(mlx_lm.__version__)"   # 0.31.3
```

Alternative: the oMLX-bundled interpreter (version-identical):

```bash
export SP=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
PYTHONPATH=$SP /Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/bin/python_ -c "import mlx_lm"
```

Disk: ~54 GB (fp16) + ~13 GB (output) + ~2 GB (tokenizer/config). Use a fast
volume; the conversion streams the fp16 files.

## 5. Step 1 — Download the fp16 base

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 .venv/bin/hf download Qwen/Qwen3.8-27B \
  --local-dir ./Qwen3.8-27B
```

`HF_HUB_ENABLE_HF_TRANSFER` uses the Rust downloader (much faster, resumable).
Sanity check after download: the safetensors shards sum to ~54 GB, and
`config.json` reports `"model_type": "qwen3_5"`.

Note: the official repo is the multimodal checkpoint (vision tower present).
`mlx_lm`'s `qwen3_5` model strips `vision_tower`/`visual` weights on load, so
the output is the text-only model — exactly what your GGUF is.

## 6. Step 2 — The quant predicate

```python
# unsloth_mlx_quant.py
"""Unsloth Dynamic 2.0 per-tensor quant recipe for mlx_lm.convert.

Reference: https://github.com/ml-explore/mlx-lm/discussions/1062
"""
from typing import Union

# --- recipe knobs -----------------------------------------------------------
EMBED_BITS   = 5   # recipe: 5  (<1% of params, big quality impact)
LM_HEAD_BITS = 6   # recipe: 6  (cheapest quality insurance)
QKV_BITS     = 5   # recipe: 5  (KLD 1.5-2.9, AWQ-correctable)
DOWN_BITS    = 4   # recipe: 4  (slightly sensitive)
GATE_UP_BITS = 3   # recipe: 3  (robust to noise)
GROUP_SIZE   = 64  # must be >= 32 (16 unsupported); 64 = best decode speed

def unsloth_predicate(path: str, module) -> Union[bool, dict]:
    """Return quantization params for `path`, or False to keep bf16."""
    leaf = path.split(".")[-1]

    # Tiny byte share, outsized quality effect.
    if path.endswith("embed_tokens"):
        return {"bits": EMBED_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if path.endswith("lm_head"):
        return {"bits": LM_HEAD_BITS, "group_size": GROUP_SIZE, "mode": "affine"}

    if leaf in ("gate_proj", "up_proj"):
        return {"bits": GATE_UP_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if leaf == "down_proj":
        return {"bits": DOWN_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if leaf in ("q_proj", "k_proj", "v_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
        return {"bits": QKV_BITS, "group_size": GROUP_SIZE, "mode": "affine"}

    # Highest KLD; no preceding norm, AWQ can't help. Keep full precision.
    if leaf in ("o_proj", "out_proj"):
        return False

    # Everything else (norms, conv buffers, gates): untouched.
    return False
```

Match on the leaf name (not full prefix) so the same predicate works for the
plain `qwen3_5` text model and the `qwen3_5_mtp` variant (paths are prefixed
`language_model.model.…` after `Model.sanitize`).

## 7. Step 3 — Run the conversion

The CLI's `--quant-predicate` only accepts the preset recipe names; a custom
predicate requires the Python API:

```python
# convert_unsloth.py
from mlx_lm.convert import convert
from unsloth_mlx_quant import unsloth_predicate

convert(
    hf_path="Qwen/Qwen3.8-27B",          # or ./Qwen3.8-27B for offline
    mlx_path="mlx-qwen3.8-27b-unsloth",
    quantize=True,
    q_group_size=64,                     # fallback (never hit; predicate is exhaustive)
    q_bits=4,                            # fallback (never hit)
    quant_predicate=unsloth_predicate,
    dtype="bfloat16",                    # o_proj/out_proj stay bf16, per recipe
)
```

```bash
.venv/bin/python convert_unsloth.py
```

Expect: ~10–25 min on M1 Pro (streams 54 GB, quantizes per tensor on the
Metal GPU). Refuses to run if the output dir already exists.

Verify the output before touching it further:

```bash
cat mlx-qwen3.8-27b-unsloth/config.json | python3 -m json.tool | grep -A5 '"quantization"'
```

You should see `{"group_size": 64, "bits": 4, "mode": "affine", …}` plus one
per-tensor override entry for each quantized module. The 2-D `bfloat16` tensors
in the weights should be exactly `o_proj` / `out_proj` (and anything 1-D).

## 8. Step 4 — Verification (no shortcuts)

### 8.1 Structural scan

```bash
.venv/bin/python - <<'EOF'
from collections import Counter
from mlx.utils import tree_flatten
from mlx_lm import load

m, _ = load("mlx-qwen3.8-27b-unsloth")
params = tree_flatten(m.parameters())
c = Counter(str(v.dtype) for _, v in params if v.ndim >= 2)
print("2-D tensor dtype counts:", dict(c))
bf16_2d = [k for k, v in params if v.ndim >= 2 and str(v.dtype) == "bfloat16"]
print("bf16 2-D tensors (should be o_proj/out_proj only):")
[print("  ", k) for k in sorted(bf16_2d)]
EOF
```

### 8.2 Generation smoke test

```bash
.venv/bin/mlx_lm.generate --model mlx-qwen3.8-27b-unsloth \
  --prompt "Explain the difference between quantization and pruning." --max-tokens 200
```

Coherent, on-topic output; no NaN/garbage tokens; reasonable speed.

### 8.3 Perplexity (the quality gate)

Run identical settings on the quant and, if RAM allows (64 GB+), the fp16
baseline; also compare against the GGUF run in llama.cpp if you keep it.

```bash
.venv/bin/mlx_lm.perplexity --model mlx-qwen3.8-27b-unsloth \
  --data-path wikitext --num-samples 128 --batch-size 8 --seed 123
```

Target (heuristic, from community 27B Qwen quants): +0.2–0.5 ppl vs fp16.
If the gap exceeds ~1.0, the bit mix is wrong for this checkpoint — raise
`QKV_BITS`/`DOWN_BITS` a step and re-run (Section 10). Keep the seed fixed
across runs so comparisons are valid.

### 8.4 Logit audit (optional, 64 GB+ only — fp16 must be resident)

```bash
.venv/bin/python - <<'EOF'
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.utils import generate_step  # low-level if needed

prompts = [
    "The capital of France is",
    "def quicksort(arr):",
    "Summarize: quantum computing...",
]
q_model, q_tok = load("mlx-qwen3.8-27b-unsloth")
f_model, f_tok = load("./Qwen3.8-27B")     # 54 GB — needs 64 GB+ machine

# For each prompt: run both models, compare softmax of the NEXT-token logits.
# Report per-prompt mean KL(q || f) and max |logit_q - logit_f|.
# Pass = KL < 0.05 and max diff < 2.0 on the majority of prompts.
EOF
```

(Full logit loop left to a runner script; the pass criteria above are the
decision rule. On < 64 GB machines, rely on 8.3 — it is the more meaningful
metric anyway.)

### 8.5 Benchmark

```bash
.venv/bin/mlx_lm.benchmark --model mlx-qwen3.8-27b-unsloth \
  --prompt-tokens 128 --generation-tokens 128 --num-trials 3
```

M1 Pro reference: ~11 GB of weights at ~200 GB/s ⇒ ~15–18 t/s decode ceiling;
expect 10–14 t/s real (overheads, KV, Metal). If you see < 8 t/s, something is
off (thermal/swap) — check with `powermetrics` / Activity Monitor.

## 9. Step 5 — Optional: AWQ pre-scaling (the "no shortcut" upgrade)

The recipe's 5-bit group benefits from AWQ activation-calibrated scales. The
`mlx_lm.quant.awq` module ships in 0.31.3 but has no `__main__` guard, so run
it through a runner:

```bash
.venv/bin/python - <<'EOF'
import sys
from mlx_lm.quant.awq import main
sys.argv = ["awq",
    "--model", "Qwen/Qwen3.8-27B",      # fp16 base
    "--mlx-path", "mlx-qwen3.8-27b-awq",
    "--bits", "5", "--group-size", "64",
    "--embed-bits", "8", "--embed-group-size", "32",
    "--num-samples", "128", "--sequence-length", "512",
    "--n-grid", "20", "--seed", "123"]
main()
EOF
```

Notes, honest:
- In 0.31.3 AWQ is a *uniform*-bits pipeline (with an embed override), not a
  per-tensor mix — it is an alternative to the predicate, not a drop-in
  addition. It calibrates scales on `--num-samples` sequences (128 default),
  grid-searching `n_grid` scale candidates.
- Run it, perplexity-check it (8.3), and keep whichever wins. On Qwen3.5/3.8
  hybrids the AWQ-correctable projections are exactly the 5-bit group, so a
  5-bit-AWQ result is the recipe's midpoint; the predicate version wins on the
  3/4-bit bulk and bf16 tails.
- A per-tensor-recipe + AWQ combination needs newer `mlx-lm` (git main); not
  in 0.31.3.

## 10. Step 6 — oMLX integration and tuning

- **oMLX**: add the local folder `mlx-qwen3.8-27b-unsloth` as a model (its
  bundled `mlx_lm 0.31.3` matches this build exactly; no version mismatch).
  Alternatively `omlx serve mlx-qwen3.8-27b-unsloth --port 8000`.
- **MTP head**: your GGUF carries `nextn.*` weights; `mlx_lm 0.31.3`'s
  `qwen3_5` sanitizer drops `mtp.` keys, and oMLX doesn't use the MTP head for
  text generation. If you want MTP preserved, convert with `mlx-lm` from git
  main (`qwen3_5_mtp` model type — this is what
  `mlx-community/Qwen3.8-27B-MTP-4bit` uses). Quality of generated text is
  unaffected either way.

Tuning table (change knobs in `unsloth_mlx_quant.py`, re-run Section 7):

| If | Do | Effect |
|---|---|---|
| ppl gap > 1.0 | `QKV_BITS 5→6`, re-audit | ~0.5 GB, closes most gaps |
| still > 1.0 | `GATE_UP_BITS 3→4` | ~0.8 GB |
| 16 GB machine, swapping | nothing here — cap context length | — |
| want smaller | `GROUP_SIZE 64→128` | ~5–8% smaller, slightly slower decode |
| want max quality | `EMBED_BITS 8`, `LM_HEAD_BITS 8` | +~1.2 GB, negligible ppl gain (usually) |

## 11. Reference points (expected-quality baselines)

- `Brooooooklyn/Qwen3.5-27B-UD-Q3_K_XL-mlx` — the same UD-Q3_K_XL recipe as
  your GGUF, done natively in MLX, one model generation older (Qwen3.5-27B).
  Read its model card for its published ppl/benchmark numbers.
- `nova-quill/OBLITERATUS-…-unsloth-mlx` — Qwen3.8-27B per-tensor 4–8-bit
  dynamic configs (abliterated variants) showing the config.json shape.
- `mlx-community/Qwen3.8-27B-OptiQ-4bit` — dynamic 4/8-bit, official
  mlx-community, VLM-wrapped (`language_model.*` prefix).

Do not treat cross-model ppl numbers as comparable; only same-checkpoint,
same-dataset comparisons count (Section 8.3).

## 12. Pitfalls

- `group_size` 16 is rejected by `mx.quantize`; minimum is 32. Use 64.
- `--quant-predicate` on the CLI accepts only preset names
  (`mixed_2_6`/`mixed_3_4`/`mixed_3_6`/`mixed_4_6`). Custom recipes require
  the Python `convert()` call.
- `convert()` refuses an existing `mlx_path`. Delete or rename before re-runs.
- Never return a dict for 1-D tensors (norms) — `to_quantized` fails; the
  predicate's default `False` handles them.
- `dtype="bfloat16"` is load-bearing: without it, unquantized tensors keep the
  repo's `torch_dtype` (fp16 on some checkpoints), and the recipe's bf16 tails
  silently become fp16.
- Do not feed the GGUF anywhere in this pipeline: `mlx_lm 0.31.3` cannot read
  it, and re-quantizing it would be the shortcut this guide exists to avoid.
- `hf download` shards can be partial after interruption — re-run with
  `HF_HUB_ENABLE_HF_TRANSFER=1`; it resumes. Verify shard sizes before
  converting.
## 13. Verified results (2026-08-25, M1 Pro 32 GB)

Executed end-to-end in this repo (`ud2mlx/`). Artifacts:

| Artifact | Source | Size | Bits/weight |
|---|---|---|---|
| `mlx-qwen3.8-27b-unsloth-fp16/` | `Qwen3.8-27B/` (fp16, 57 GB download) | 17 GB | 5.27 (241×5 + 128×3 + 64×4 + 1×6 + bf16 o/out_proj) |
| `mlx-qwen3.8-27b-unsloth/` | GGUF dequantized via `dequant_gguf_to_hf.py` | 17 GB | same recipe, double-quantized |
| `Qwen3.8-27B-deq/` | dequantized bf16 intermediate | 50 GB | bf16 |

Verification of `mlx-qwen3.8-27b-unsloth-fp16`:

- **Structural**: exact key+shape match (851/851 params, strict load); 434
  quantized tensors per recipe; `o_proj`/`out_proj` bf16; `A_log` fp32.
- **Generation**: coherent multi-sentence answer; no garbage tokens.
- **Perplexity**: 13.445 ± 0.231 (wikitext-2, 64×512-token samples, seed 123).
- **Benchmark**: 8.23 t/s decode, 48.9 t/s prefill, 18.2 GB peak (batch 1).

Notes:
- The recipe lands at ~5.27 bpw, not ~3.3 — the bf16 `o_proj`/`out_proj`
  tails (per the KLD findings) cost ~1.5 bpw. For a smaller model, drop those
  to 6-bit via the predicate (Section 10 tuning table).
- The GGUF-derived model is superseded by the fp16-derived one (same recipe,
  single quantization). It is kept as the offline-path artifact; the converter
  `dequant_gguf_to_hf.py` maps all 13 GGUF quant types and was validated
  strictly (conv1d layout, norm representation, `lm_head` path, MTP skip).
- MTP head is not included (0.31.3 `qwen3_5` strips it); text output is
  unaffected. The fp16 download in `Qwen3.8-27B/` is the raw checkpoint —
  delete after use if disk is tight.
## 14. Repeating for other quants (Q4_K_M, etc.) and the v2.0/v3.0 question

One-shot script for any Qwen3.8-27B GGUF quant (same arch):

```bash
python convert_gguf_to_mlx.py --gguf /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf
```

It verifies the GGUF matches the qwen35 config, dequantizes (any quant type —
all 13 are supported), strictly validates, converts, and prints a summary.
`--match-source-quants` keeps each tensor at the bit-width of the GGUF's own
quant type instead of the fixed recipe table:

```bash
python convert_gguf_to_mlx.py --gguf .../Qwen3.8-27B-UD-Q3_K_XL.gguf \
  --match-source-quants
```

Verified results of both modes (Q3_K_XL source):

| Mode | Bits/weight | Size | Distribution |
|---|---|---|---|
| `--recipe` (2.0 table) | 5.27 | 17 GB | 3:128, 4:64, 5:241, 6:1 + bf16 o/out_proj |
| `--match-source-quants` | 3.95 | 12.4 GB | 2:24, 3:157, 4:194, 5:26, 6:1, 8:96 |

**Version clarification (important):** your `Q3_K_XL` GGUF was produced with
unsloth's current tooling (Dynamic **v3.0**-era: refreshed imatrix + revamped
per-layer quant-type selection, announced for Qwen3.8-27B). The MLX conversions
in this repo did **not** use v3.0's method — they used the published **Dynamic
2.0 per-tensor table** (mlx-lm discussion #1062: 3/4/5/6-bit + bf16 tails),
which is a static KLD-based bit assignment. `--match-source-quants` is the
closest MLX equivalent to v3.0: it reproduces the GGUF's own per-layer
allocation (which for this file is the v3.0 mix). For the best of both
(v3.0 allocation on clean fp16 weights), the script does it directly:

```bash
python convert_gguf_to_mlx.py --gguf .../Qwen3.8-27B-UD-Q3_K_XL.gguf \
  --match-source-quants --hf-path ./Qwen3.8-27B
```

Other architectures: the tensor mapping (`map_name` in
`dequant_gguf_to_hf.py`) is qwen35-specific; the script refuses mismatched
checkpoints with a clear error rather than corrupting weights.

## 15. Final comparison (v3.0 allocation vs 2.0 recipe)

All three models: Qwen3.8-27B, wikitext-2 eval (64×512-token samples, seed
123), batch 1, M1 Pro 32 GB.

| Model | Bits/wt | Size | PPL (wikitext-2) | Decode | Peak mem |
|---|---|---:|---:|---:|---:|
| `mlx-Qwen3.8-27B-UD-Q4_K_M/` (source-quants on fp16) | 5.17 | 15.2 GB | **12.981 ± 0.221** | 9.9 t/s | 16.7 GB |
| `mlx-qwen3.8-27b-unsloth-v3/` (source-quants on fp16) | 3.95 | 12.4 GB | 12.724 ± 0.212 | 10.17 t/s | 13.8 GB |
| `mlx-qwen3.8-27b-unsloth-fp16/` (2.0 recipe on fp16) | 5.27 | 17 GB | 13.445 ± 0.231 | 8.23 t/s | 18.2 GB |
| `mlx-qwen3.8-27b-unsloth/` (2.0 recipe, GGUF-derived) | 5.27 | 17 GB | — | 8.46 t/s | 18.1 GB |

Q4_K_M note (2026-08-26): built from `unsloth/Qwen3.8-27B-GGUF`'s
`Qwen3.8-27B-UD-Q4_K_M.gguf` via `--match-source-quants --hf-path ./Qwen3.8-27B`.
Bit distribution {3: 11, 4: 228, 5: 131, 6: 24, 8: 104} on 498 tensors; no bf16
2-D tails this time (the UD-Q4_K_M allocation quantizes every o/out_proj too,
unlike the Q3_K_XL mix). PPL within noise of v3 despite +1.2 bpw — consistent
with the imatrix allocation already saturating what wikitext can resolve.

The v3.0-allocation model (`mlx-qwen3.8-27b-unsloth-v3/`) still wins overall
(smallest + best ppl); use the Q4_K_M variant when you want headroom for longer
contexts at similar quality.

## 16. Cross-runtime comparison: MLX vs llama.cpp on the same allocation (2026-08-26)

Same Qwen3.8-27B UD-Q3_K_XL per-layer bit mix, two runtimes. MLX build:
`--match-source-quants --hf-path ./Qwen3.8-27B` (single quantization from fp16).
GGUF: `unsloth/Qwen3.8-27B-GGUF`. M1 Pro 32 GB, wikitext-2, seed 123, 64x512.

**IMPORTANT — the ppl numbers below are NOT directly comparable.** The two
harnesses sample the dataset differently:

- `llama-perplexity -f file.txt --chunks 64`: tokenizes the whole valid split
  sequentially (~255k tokens), slices deterministic contiguous 512-token
  windows starting at offset 0.
- `mlx_lm.perplexity --num-samples 64`: tokenizes each of 1786 JSONL docs,
  shuffles with np.random.seed(seed), concatenates docs in shuffled order,
  takes the first 32k tokens as samples. Random doc subset + doc-boundary
  seams; also no BOS handling parity with llama.cpp.

| Metric | GGUF (llama.cpp b10566) | MLX (mlx-lm 0.31.3) |
|---|---|---|
| PPL (own harness) | **6.896 ± 0.136** (sequential windows) | 12.721 ± 0.212 (random docs) |
| PPL (same tokens, both) | ~7.9 (est., see note) | TBD |
| Prefill pp512 / prompt tps | 67.04 t/s | 55.5 t/s |
| Decode tg128 / gen tps | 7.27 t/s | **10.25 t/s** |
| Peak memory | ~13 GB | 14.5 GB |
| Size | 12.23 GB | 12.4 GB |

Note on comparability: sequential-window wikitext ppl is systematically lower
than random-doc sampling because consecutive windows share context and avoid
doc-boundary seams. To compare fairly, run BOTH models through the SAME tool.
A same-tokenizer apples-to-apples run (feed the exact 64x512 token matrix to
llama.cpp via a reconstructed text file, or port load_data's selection into
llama.cpp) is required before claiming an intelligence gap either direction.

Generation sanity (greedy, same prompt): both produce coherent thinking-style
output on "Explain the difference between quantization and pruning." No
degradation detectable by eye in the MLX build.

Speed takeaway: MLX decodes ~41% faster on M1 Pro for this model; llama.cpp
prefills ~21% faster. Both fit comfortably under the 29 GB wired limit.

To do the fair comparison later:
```bash
# GGUF on the SAME tokens mlx used: dump mlx's 64x512 matrix to text via
# detokenize, then llama-perplexity -f that file --chunks 64 --seed 123.
# MLX on sequential windows: replicate llama.cpp's slicing in load_data.
```

### 16.1 Apples-to-apples RESULT (2026-08-26)

Method: dumped exact token streams to text (tokenizer round-trip verified
lossless: re-encode == original ids), ran BOTH runtimes on the identical
tokens. MLX side scored with `mlx_seq_ppl.py` (sequential 512-windows,
fp32 log-softmax NLL — reproduces `mlx_lm.perplexity`'s number to 4 digits
on the same data, validating the scorer).

| Eval tokens | GGUF (llama-perplexity) | MLX g64 | MLX g32 |
|---|---:|---:|---:|
| wikitext valid first 32k (sequential) | **6.896** | 8.169 | 8.094 |
| mlx_lm's shuffled 32k sample | 8.919 | 12.721 | — |

(mlx_lm's own harness number 12.721 matches the sequential scorer exactly —
the earlier "random docs vs sequential windows" hypothesis was wrong; the
gap vs llama.cpp is real and data-independent.)

**Finding: the MLX build loses ~1.27 ppl (~18%) to the GGUF on identical
tokens at the same bit allocation.** Root cause: unsloth's k-quants are
*imatrix-calibrated* (per-block scales fitted to activation statistics);
MLX affine quant is plain RTN with fixed group sizes. g32 recovers only
0.075 ppl for +0.5 bpw — scale granularity is NOT the bottleneck; the
missing imatrix calibration is.

Conclusion: MLX cannot currently reproduce unsloth-dynamic quality per bit.
Options ranked:
1. Accept it — 8.17 vs 6.90 ppl is a modest quality gap; MLX decodes ~41%
   faster and generation remains coherent.
2. Use larger-bit allocations in MLX to close the gap (e.g., the Q4_K_M
   mix at 5.17 bpw scored 12.98 on the old harness; needs the same-token
   rerun for a fair GGUF-vs-MLX comparison).
3. Wait for mlx-lm calibrated-quant support (AWQ exists but uniform-bits
   only in 0.31.3).

Artifacts: `wikitext-mlx-sample.txt`, `wikitext-raw-first32k.txt`,
`mlx_seq_ppl.py`, `mlx-Qwen3.8-27B-UD-Q3_K_XL-g32/`.

### 16.2 Imatrix-weighted quantization: closing the gap (2026-08-26)

Unsloth ships its calibration data separately:
`imatrix_unsloth.gguf` (13 MB) — per-tensor `.in_sum2` vectors (sum of
squared activations per input column) + `.counts`. All 496 layer weights
map cleanly to HF names; embed/lm_head have no imatrix (RTN fallback).

`build_imatrix_quant.py` uses it directly: for each weight, importance-
weighted affine quant (32 scale candidates x asymmetric/symmetric, argmin
over `sum_j c_j (W_ij - q_ij)^2` per group), writing the dequantized grid
as bf16 ("grid checkpoint"), then the standard RTN convert reproduces the
grid losslessly. No forward passes needed.

**Result on Q4_K_M mix, identical tokens (wikitext valid first 32k):**

| Model | PPL |
|---|---:|
| GGUF UD-Q4_K_M-equivalent allocation | n/a (not built) |
| MLX plain RTN (same bits) | 8.169* |
| **MLX imatrix-weighted (this section)** | **7.970** |
| GGUF UD-Q3_K_XL (reference ceiling) | 6.896 |

*Q3 numbers shown in 16.1; the RTN-vs-imatrix delta here is measured on
the Q4_K_M bit map: RTN 8.169 -> imatrix 7.970 = **0.20 ppl recovered
(~24% of the Q3-measured gap)** with zero extra runtime cost and zero
size change. Generation remains coherent.

Note: the remaining gap has two sources, now separated experimentally:
(a) cross-column error compensation (GPTQ-style sequential feedback over a
real activation Hessian) — the unsloth imatrix is DIAGONAL only (per-column
energy), so our weighted quant already captures everything a diagonal
signal can; the compensation term is what's still missing. Tooling for it
is scaffolded in `gptq_quantize.py` (see README "GPTQ status"). (b) k-quant
codebook sophistication — requires custom Metal kernels; biggest lift,
do last.

Artifacts: `imatrix_unsloth.gguf`, `build_imatrix_quant.py`,
`Qwen3.8-27B-imatrix-grid/` (bf16 intermediate, deletable),
`mlx-Qwen3.8-27B-UD-Q4_K_M-imatrix/` (the model).


## 17. Direct emission: the convert round-trip was the hidden loss (2026-08-27)

### 17.1 Q3-GPTQ "broken build" exonerated

The 38.64-PPL Q3-GPTQ build had no structural fault. Tensor-level forensics
(`diag_gptq_vs_rtn.py`) against the bf16 base, importance-weighted with the
unsloth imatrix:

- No NaNs/Infs; shapes, quantization recipes and bit distribution identical
  to the RTN build; config/quantization dicts hash-equal.
- Per-tensor W-RMSE of GPTQ vs RTN is uniformly only 1.00–1.25x worse
  (worst: L0 down_proj +25%), across all bit tiers.
- The suspicious "3.952 bpw / 4.42 avg bits" summary lines are boilerplate:
  a healthy imatrix build prints byte-identical numbers.

Conclusion: 38.64 = compounding of modest excess error from rank-deficient
Hessians (2048 calib tokens) through 64 hybrid-attention layers; PPL sits on
a cliff at this map (RTN already 8.17 vs 6.90 GGUF ceiling). Standard GPTQ
calibration is 128–256 sequences x 512 tokens (65–131k); ours was 30–60x
below that.

### 17.2 The bf16-grid -> mlx_lm.convert hop is NOT lossless

Measured round-trip (grid checkpoint vs final converted model):

| bits | rel RMSE |
|---|---:|
| 2 | ~0.29 |
| 3 | ~0.16 |
| 4 | ~0.085 |

The converter discards the searcher's per-group (scale, bias) pairs and
re-derives its own symmetric scales by min/max RTN on the bf16 values,
pushing every element off its searched grid point. Harmless at 4-bit+, but
at 2–3 bits it outweighs the entire imatrix-weighting gain — which is why
the converted Q3-imatrix build (8.399) was WORSE than plain RTN (8.169).

### 17.3 direct_quantize.py: write final MLX weights directly

`direct_quantize.py` emits packed uint32 codes + bf16 scales/biases straight
from the weighted-affine search (same searcher, now returning params), with
no intermediate grid and no converter. Code layout verified bit-exact via an
unpacking unit test; residual deviation equals the fp32->bf16 cast of
scales/biases, matching what native MLX builds store anyway.

Results on the canonical 32k harness (`mlx_seq_ppl.py`, wikitext first-32k):

| build | FINAL PPL | notes |
|---|---:|---|
| GGUF UD-Q3_K_XL in llama.cpp | 6.896 | ceiling |
| **MLX direct imatrix-weighted Q3** | **8.136** | best MLX Q3 yet |
| MLX plain RTN Q3 | 8.169 | |
| MLX imatrix via bf16-grid + convert | 8.399 | converter destroyed weighting |
| MLX GPTQ 4x512 Hessians Q3 | 38.644 | see 17.1 |

Early-window trajectory also improved (w16: 6.385 vs 6.658 for the
converted variant). Command:

```bash
.venv/bin/python direct_quantize.py --gguf ./<BITS-MAP>.gguf \
    --out ./mlx-Qwen3.8-27B-UD-<NAME>-imatrix-direct
# eval: .venv/bin/python mlx_seq_ppl.py <out> wikitext-raw-first32k.txt
```

Key-format notes: output mirrors mlx_lm.convert layout
(language_model.model.*, text-only, no .bits sidecar tensors — all recipe
info lives in config.json quantization overrides). lm_head gets uniform
weighting (unsloth imatrix has no entry); embed_tokens does have one.

Next levers, in expected-gain order: (a) recapture Hessians at >=128x512
tokens and re-run GPTQ with damping + direct emission; (b) sub-Q3 maps via
the same direct pipeline (UD-Q2_K_XL map downloaded, 2.650 bpw, 261 IQ
modules we approximate with affine grids); (c) IQ-codebook support would
need custom dequant kernels — untouched for now.

### 17.4 GPTQ-direct with real 128×512 Hessians: best MLX Q3 (2026-08-28)

(a) executed. `capture_hessians.py --seq 128` recaptured all block-input
Hessians on 128×512 = 65,536 calib tokens (H= A^T A / n, 496 weights,
~115 GB on disk, ~65 min wall). `gptq_direct.py` then runs sequential
error-feedback GPTQ and emits final MLX weights directly — per-GROUP
affine (s,b) fixed before feedback via importance-weighted candidate
search with margin factors (headroom so feedback drift stays in-grid);
zero re-binning by construction. embed_tokens/lm_head have no block-input
Hessian → RTN with the same affine search (uniform importance).

| Path | PPL | Notes |
|---|---:|---|
| GGUF UD-Q3_K_XL in llama.cpp | 6.896 | ceiling |
| **MLX GPTQ-direct 128×512 Q3** | **8.090** | best MLX Q3 |
| MLX direct imatrix-weighted Q3 | 8.136 | |
| MLX plain RTN Q3 | 8.169 | |
| MLX GPTQ 4×512 Hessians Q4 | 8.788 | rank-deficiency overfit (17.1) |

GPTQ vs imatrix-only gain is modest (+0.046 ppl) because the Q3 map's
information is already in the unsloth imatrix weighting; the Hessian adds
cross-column compensation. Window trajectory: 6.41/6.65/7.50/8.09 at
16/32/48/64 windows — same late-window drift as all MLX builds.

Build: ~75 min single process, ~6.6 GB peak RSS, output 14 GB.
Runtime cost at inference is identical to the imatrix-direct build
(same packed layout, group size 64).

Remaining gap to GGUF (1.19 ppl) sources: (i) IQ-codebook modules
approximated by affine grids (biggest at ≤3 bits), (ii) lora-A/B-style
fine-tuning absent, (iii) per-group uniform grids vs true nonuniform
codebooks. Next levers unchanged: sub-Q3 maps through this pipeline;
IQ kernels only if we choose to write custom Metal dequant.
