#!/usr/bin/env python3
"""Direct fp16-HF-base -> kquant IQ2 checkpoint (native mlx-kquant codecs).

Replicates the unsloth UD-Q2_K_XL bit-map recipe WITHOUT the broken
GGUF->mlx_lm conversion hop: reads the per-tensor codec map + importance
matrix from unsloth's artifacts, but quantizes OUR unquantized HF base
(Qwen3.8-27B/) directly with kq.quantize. No V-reorder inversion, no
A<->A_log confusion, no per-row rescale question - those were all
artifacts of dequantizing the GGUF.

Orientation notes (verified):
- HF linear weights are (out, in); kq.quantize wants K = last dim. GGUF
  stores (in, out) - same K, just transposed display. No data movement.
- imatrix vectors are per-INPUT-channel, unaffected by the GGUF's V-reorder
  EXCEPT ssm_out (linear_attn.out_proj), whose input channels are reordered
  in GGUF space: gguf head g -> hf head (g%16)*3 + g//16. Those vectors are
  permuted back here.
- Norms: gguf stores absolute values (base + 1) for all RMS norms except
  linear_attn.norm. We quantize our base, so we add the +1 ourselves.
- conv1d: HF (out, 1, kernel) -> mlx (out, kernel, 1) via transpose.
- A_log / dt_bias: pass through bf16 from base (correct runtime semantics).

Output: mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct/ (kquant checkpoint, loads via
mlx_kquant.loader or patch_mlx_lm_load + mlx_seq_ppl.py).
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_kquant import quantize as kq_encode
from mlx_kquant.imatrix import load_imatrix
from mlx_kquant.nn import bytes_per_row

sys.path.insert(0, str(Path(__file__).parent / "src" / "ud2mlx"))
from dequant_gguf_to_hf import map_name  # noqa: E402

BASE_DIR = Path("./Qwen3.8-27B")
GGUF_MAP_JSON = "/tmp/q2_map_gguf.json"  # gguf tensor name -> codec type name
IMATRIX_PATH = "./imatrix_unsloth.gguf"
OUT_DIR = Path("./mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct")
SRC_CONFIG_DIR = Path("./mlx-Qwen3.8-27B-UD-Q2_K_XL-kq")  # aux + config donor
NUM_LAYERS = 64

CODEC_NAME = {  # gguf enum name -> kquant codec string
    "Q2_K": "q2_k", "Q3_K": "q3_k", "Q4_K": "q4_k", "Q5_K": "q5_k",
    "Q6_K": "q6_k", "Q8_0": "q8_0",
    "IQ1_S": "iq1_s", "IQ1_M": "iq1_m", "IQ2_XXS": "iq2_xxs",
    "IQ2_XS": "iq2_xs", "IQ2_S": "iq2_s", "IQ3_XXS": "iq3_xxs",
    "IQ3_S": "iq3_s", "IQ4_XS": "iq4_xs", "IQ4_NL": "iq4_nl",
}
PREFIX_MAP = {
    "token_embd.weight": "model.language_model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "model.language_model.norm.weight",
}
LEAF_HF = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
}
FFN_PROJ = {
    "ffn_gate.weight": "gate_proj",
    "ffn_up.weight": "up_proj",
    "ffn_down.weight": "down_proj",
}


def gguf_to_hf_name(gguf_name: str):
    """GGUF tensor name -> base HF name (None for MTP/unused)."""
    if gguf_name in PREFIX_MAP:
        return PREFIX_MAP[gguf_name]
    if not gguf_name.startswith("blk."):
        return None
    idx, rest = gguf_name[4:].split(".", 1)
    i = int(idx)
    if i >= NUM_LAYERS:
        return None  # MTP block
    if rest in LEAF_HF:
        return f"model.language_model.layers.{i}.{LEAF_HF[rest]}"
    if rest in FFN_PROJ:
        return f"model.language_model.layers.{i}.mlp.{FFN_PROJ[rest]}.weight"
    return None


def mlx_key(hf_name: str):
    """HF name -> mlx_lm qwen35 checkpoint key (same rules as gguf_to_kquant)."""
    if hf_name == "model.language_model.embed_tokens.weight":
        return "language_model.model.embed_tokens"
    if hf_name == "lm_head.weight":
        return "language_model.lm_head"
    assert hf_name.startswith("model.language_model."), hf_name
    rest = hf_name[len("model.language_model."):]
    if rest.endswith(".weight"):
        rest = rest[: -len(".weight")]
    return f"language_model.model.{rest}"


def head_perm_inv():
    """Vector that maps gguf-tiled 48-head order -> hf grouped order.

    gguf head g corresponds to hf head (g%16)*3 + g//16 (verified on
    ssm_alpha/dt tensors in an earlier session, llama.cpp conversion/qwen.py).
    """
    out = np.empty(48, dtype=np.int64)
    for g in range(48):
        out[(g % 16) * 3 + g // 16] = g
    return out


def main():
    t0 = time.time()
    gguf_map = json.load(open(GGUF_MAP_JSON))
    codec_by_hf = {}
    for gname, ttype in gguf_map.items():
        hf = gguf_to_hf_name(gname)
        if hf is None:
            continue
        codec = CODEC_NAME.get(ttype)
        codec_by_hf[hf] = codec  # None for F32 aux

    # importance vectors keyed by HF name
    raw_im = load_imatrix(IMATRIX_PATH)
    P = head_perm_inv()
    imp_by_hf = {}
    for gname, vec in raw_im.items():
        hf = gguf_to_hf_name(gname)
        if hf is None:
            continue
        if hf.endswith("linear_attn.out_proj.weight"):
            # out_proj imatrix: gguf tiled head order -> hf grouped order
            v = np.asarray(vec, dtype=np.float32)
            v = v.reshape(48, -1)
            v = v[P].copy()
            imp_by_hf[hf] = v.reshape(-1)
        else:
            imp_by_hf[hf] = np.asarray(vec, dtype=np.float32)
    print(f"[1/4] codecs for {len(codec_by_hf)} hf tensors; "
          f"imatrix hits {len(imp_by_hf)} ({time.time()-t0:.0f}s)")

    shard_files = sorted(BASE_DIR.glob("model-*.safetensors"))
    tensors = {}       # full checkpoint key -> packed/aux array
    per_tensor = {}    # module key -> codec
    rows = []          # (key, nbytes) for sharding
    stats = {"n_quant": 0, "n_aux": 0, "missing_im": 0}
    total_bytes = 0

    shard_iter = enumerate(shard_files, 1)
    for si, sf in shard_iter:
        d = dict(mx.load(str(sf)))
        for hf_name in list(d):
            if not hf_name.startswith(("model.language_model.", "lm_head.")):
                continue  # skip visual / mtp
            arr = d[hf_name]
            key = mlx_key(hf_name)
            codec = codec_by_hf.get(hf_name, "?")
            if codec == "?":
                raise KeyError(f"no codec for {hf_name}")

            if codec is None:
                # aux / norms / A_log / dt_bias / conv1d
                if hf_name.endswith(("layernorm.weight", "q_norm.weight",
                                     "k_norm.weight")) or \
                   hf_name == "model.language_model.norm.weight":
                    arr = mx.astype(arr, mx.bfloat16) + 1
                elif hf_name.endswith("linear_attn.norm.weight"):
                    arr = mx.astype(arr, mx.bfloat16)
                elif hf_name.endswith("linear_attn.conv1d.weight"):
                    arr = mx.astype(arr, mx.bfloat16).transpose(0, 2, 1)
                elif hf_name.endswith(("A_log", "dt_bias")):
                    arr = mx.astype(arr, mx.float32)
                else:
                    raise ValueError(f"unhandled aux tensor {hf_name}")
                # Final checkpoint key. For A_log/dt_bias the loader wants the
                # bare module key (language_model.model.layers.N.linear_attn.A_log),
                # not a ".weight" suffix. All other aux tensors end in .weight.
                final_key = key + ".weight"
                if hf_name.endswith(("A_log", "dt_bias")):
                    final_key = key
                tensors[final_key] = arr
                rows.append((final_key, int(arr.nbytes)))
                total_bytes += int(arr.nbytes)
                stats["n_aux"] += 1
            else:
                w = mx.astype(arr, mx.float32)
                if w.ndim != 2:
                    raise ValueError(f"{hf_name}: expected 2D, got {w.shape}")
                imp = imp_by_hf.get(hf_name)
                if imp is not None and imp.shape[0] != w.shape[1]:
                    raise ValueError(
                        f"{hf_name}: imatrix {imp.shape} vs K={w.shape[1]}")
                if imp is None:
                    stats["missing_im"] += 1
                imp_arg = mx.array(imp) if imp is not None else None
                wq, _ = kq_encode(w, codec, imatrix=imp_arg)
                mx.eval(wq)
                n_out = w.shape[0]
                bpr = bytes_per_row(codec, w.shape[1])
                assert wq.nbytes == n_out * bpr, \
                    f"{hf_name}: {wq.nbytes} != {n_out}x{bpr}"
                tensors[key + ".weight"] = wq.reshape(n_out, bpr)
                tensors[key + ".scales"] = mx.zeros((1,), mx.uint8)  # bare .scales (loader expects <m>.scales, not <m>.weight.scales)
                rows.append((key + ".weight", int(wq.nbytes)))
                rows.append((key + ".scales", 1))
                per_tensor[key] = codec
                total_bytes += int(wq.nbytes)
                stats["n_quant"] += 1
                del d[hf_name], arr, w, wq
        print(f"  shard {si}/{len(shard_files)} done "
              f"({time.time()-t0:.0f}s, {total_bytes/1e9:.1f} GB out)")

    print(f"[2/4] {stats}, total {total_bytes/1e9:.2f} GB "
          f"({time.time()-t0:.0f}s)")

    cfg = json.loads((SRC_CONFIG_DIR / "config.json").read_text())
    cfg["quantization"] = {"mode": "kquant", "per_tensor": per_tensor}
    assert len(per_tensor) == stats["n_quant"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = 2 * 2**30
    shards, cur, cur_bytes = [], [], 0
    for k, nb in rows:
        if cur and cur_bytes + nb > target:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(k)
        cur_bytes += nb
    if cur:
        shards.append(cur)

    print(f"[3/4] writing {len(shards)} shards")
    for i, keys in enumerate(shards, 1):
        sd = {k: tensors[k] for k in keys}
        mx.save_safetensors(
            str(OUT_DIR / f"model-{i:05d}-of-{len(shards):05d}.safetensors"), sd)
        del sd
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    for aux in ("tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "generation_config.json",
                "special_tokens_map.json", "processor_config.json",
                "preprocessor_config.json"):
        src = SRC_CONFIG_DIR / aux
        if src.exists():
            (OUT_DIR / aux).write_bytes(src.read_bytes())

    print(f"[4/4] done in {time.time()-t0:.0f}s: {OUT_DIR}")


if __name__ == "__main__":
    main()
