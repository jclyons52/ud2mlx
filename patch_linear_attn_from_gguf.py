#!/usr/bin/env python3
"""Transplant GGUF linear-attn tensors into the kq-direct build.

Hypothesis test: unsloth's GGUF stores linear_attn a/b (and dt_bias) from a
DIFFERENT snapshot (per-row rescaled vs our local base - open question in
RESUME-NOTES). Replace every linear_attn tensor in mlx-...-kq-direct with
GGUF-derived values, converted from llama.cpp tiled V-head order back to HF
grouped order, then requantized with the same codec + imatrix.

Head mapping: gguf head g corresponds to hf head (g%16)*3 + g//16, so
hf row-block h takes gguf row-block g(h) = (h%3)*16 + h//3.
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from mlx_kquant import quantize as kq_encode
from mlx_kquant.imatrix import load_imatrix
from mlx_kquant.nn import bytes_per_row

sys.path.insert(0, str(Path(__file__).parent / "src" / "ud2mlx"))
from direct_kquant_q2 import OUT_DIR, head_perm_inv  # noqa: E402

GGUF = "./Qwen3.8-27B-UD-Q2_K_XL.gguf"
CODEC_NAME = {
    "Q2_K": "q2_k", "Q3_K": "q3_k", "Q4_K": "q4_k", "Q5_K": "q5_k",
    "Q6_K": "q6_k", "Q8_0": "q8_0", "IQ1_S": "iq1_s", "IQ1_M": "iq1_m",
    "IQ2_XXS": "iq2_xxs", "IQ2_XS": "iq2_xs", "IQ2_S": "iq2_s",
    "IQ3_XXS": "iq3_xxs", "IQ3_S": "iq3_s", "IQ4_XS": "iq4_xs",
}
GGUF_T = {
    "in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate",
    "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta",
    "out_proj": "ssm_out",
}
NUM_K, NUM_V, DV = 16, 48, 128


def g_of_h(h: int) -> int:
    return (h % 3) * 16 + h // 3


def heads_to_hf(rows_tiled: np.ndarray) -> np.ndarray:
    """(48*DV, ...) tiled -> grouped (HF) order along axis 0."""
    rb = rows_tiled.reshape(48, -1, *rows_tiled.shape[1:])
    out = np.empty_like(rb)
    for h in range(48):
        out[h] = rb[g_of_h(h)]
    return out.reshape(rows_tiled.shape)


def cols_to_hf(cols_tiled: np.ndarray) -> np.ndarray:
    """(in_dim, out_dim) rows = input channels, 48 head blocks of 128 -> HF order."""
    cb = cols_tiled.reshape(48, -1, *cols_tiled.shape[1:])
    out = np.empty_like(cb)
    for h in range(48):
        out[h] = cb[g_of_h(h)]
    return out.reshape(cols_tiled.shape)


def main():
    t0 = time.time()
    r = GGUFReader(GGUF, "r")
    gmap = {t.name: t for t in r.tensors}
    raw_im = load_imatrix("./imatrix_unsloth.gguf")
    P = head_perm_inv()  # gguf position -> hf position (vector perm)

    # index my build
    loc = {}
    for f in sorted(OUT_DIR.glob("model-*.safetensors")):
        d = mx.load(str(f))
        for k in d:
            loc[k] = (f, k)
        del d
    cfg = json.loads((OUT_DIR / "config.json").read_text())
    per_tensor = cfg["quantization"]["per_tensor"]

    def gguf_deq(name):
        t = gmap[name]
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    n_patch = 0
    for layer in range(64):
        repl = {}  # checkpoint key -> new packed array
        for mod, gleaf in GGUF_T.items():
            gname = f"blk.{layer}.{gleaf}.weight"
            hf_key = f"language_model.model.layers.{layer}.linear_attn.{mod}.weight"
            if gname not in gmap:  # full-attention layer: no linear_attn tensors
                continue
            codec = per_tensor[hf_key.removesuffix(".weight")]
            gguf_codec = CODEC_NAME[gmap[gname].tensor_type.name]
            w = gguf_deq(gname)  # gguf (in, out) -> dequantize gives (out, in)
            if w.shape[0] in (10240, 6144) and mod in ("in_proj_qkv", "in_proj_z"):
                if mod == "in_proj_qkv":
                    qk, v = w[:4096], heads_to_hf(w[4096:])
                    w = np.concatenate([qk, v], axis=0)
                else:
                    w = heads_to_hf(w)
            elif mod in ("in_proj_a", "in_proj_b"):
                w = heads_to_hf(w)  # (48, 5120)
            elif mod == "out_proj":
                w = cols_to_hf(w.T).T  # permute input cols (in=6144)
            # encode
            w32 = mx.array(np.ascontiguousarray(w), mx.float32)
            imp = raw_im.get(gname)
            if imp is not None and mod == "out_proj":
                imp = heads_to_hf(
                    np.asarray(imp, dtype=np.float32).reshape(48, -1)
                ).reshape(-1)
            imp_arg = mx.array(imp) if imp is not None else None
            wq, _ = kq_encode(w32, codec, imatrix=imp_arg)
            mx.eval(wq)
            bpr = bytes_per_row(codec, w32.shape[1])
            assert wq.nbytes == w32.shape[0] * bpr
            if gguf_codec != codec:
                print(f"  note {gname}: gguf {gguf_codec} vs ours {codec}")
            repl[hf_key] = wq.reshape(w32.shape[0], bpr)
            repl[hf_key.removesuffix(".weight") + ".scales"] = mx.zeros((1,), mx.uint8)

        # aux: A_log, dt_bias, conv1d
        if f"blk.{layer}.ssm_a" not in gmap:
            continue  # full-attention layer
        A = gguf_deq(f"blk.{layer}.ssm_a").flatten()          # A = -exp(A_log), tiled
        A_hf = A[head_perm_inv()]                              # gguf pos -> hf pos
        repl[f"language_model.model.layers.{layer}.linear_attn.A_log"] = \
            mx.array(np.log(-A_hf), mx.bfloat16)
        dt = gguf_deq(f"blk.{layer}.ssm_dt.bias").flatten()
        repl[f"language_model.model.layers.{layer}.linear_attn.dt_bias"] = \
            mx.array(dt[head_perm_inv()], mx.bfloat16)
        conv = gguf_deq(f"blk.{layer}.ssm_conv1d.weight")      # (4, 10240): (kernel, ch)
        conv = conv.T                                          # (ch, kernel)
        conv = np.concatenate([conv[:4096], heads_to_hf(conv[4096:])], axis=0)
        repl[f"language_model.model.layers.{layer}.linear_attn.conv1d.weight"] = \
            mx.array(np.ascontiguousarray(conv), mx.bfloat16).reshape(10240, 4, 1)

        # write into the owning shard
        by_shard = {}
        for k, arr in repl.items():
            f, _ = loc[k]
            by_shard.setdefault(f, {})[k] = arr
        for f, upd in by_shard.items():
            d = mx.load(str(f))
            d.update(upd)
            tmp = str(f) + ".new.safetensors"
            mx.save_safetensors(tmp, d)
            os.replace(tmp, f)
            del d
        n_patch += len(repl)
        if (layer + 1) % 8 == 0:
            print(f"  layer {layer+1}/64 ({time.time()-t0:.0f}s)", flush=True)

    print(f"patched {n_patch} arrays in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
