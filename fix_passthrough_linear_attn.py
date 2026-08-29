#!/usr/bin/env python3
"""Fix linear-attn tensors in the kq GGUF-passthrough build.

The passthrough build stored GGUF wire bytes verbatim, which is wrong for:
- A_log: GGUF ssm_a holds A = -exp(A_log) in tiled head order -> store
  log(-A) in HF grouped order (fp32).
- dt_bias: tiled -> grouped (fp32).
- conv1d: v-channel segment tiled -> grouped.
- attn_qkv v rows, attn_gate rows, ssm_alpha/beta rows, ssm_out input cols:
  requantized after tiled -> grouped head unpermute.

Everything else stays bit-exact GGUF. Result should hit the llama.cpp
ceiling (~7.18) if the MLX runtime + harness are faithful.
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
from direct_kquant_q2 import head_perm_inv  # noqa: E402

GGUF = "./Qwen3.8-27B-UD-Q2_K_XL.gguf"
BUILD = Path("./mlx-Qwen3.8-27B-UD-Q2_K_XL-kq")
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


def heads_to_hf(rows_tiled: np.ndarray) -> np.ndarray:
    P = head_perm_inv()
    rb = rows_tiled.reshape(48, -1, *rows_tiled.shape[1:])
    return rb[P].reshape(rows_tiled.shape)


def main():
    t0 = time.time()
    r = GGUFReader(GGUF, "r")
    gmap = {t.name: t for t in r.tensors}
    raw_im = load_imatrix("./imatrix_unsloth.gguf")

    loc = {}
    for f in sorted(BUILD.glob("model-*.safetensors")):
        d = mx.load(str(f))
        for k in d:
            loc[k] = (f, k)
        del d
    cfg = json.loads((BUILD / "config.json").read_text())
    per_tensor = cfg["quantization"]["per_tensor"]

    def gguf_deq(name):
        t = gmap[name]
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    def encode(w, codec, gname):
        imp = raw_im.get(gname)
        imp_arg = mx.array(imp) if imp is not None else None
        wq, _ = kq_encode(mx.array(np.ascontiguousarray(w), mx.float32),
                          codec, imatrix=imp_arg)
        mx.eval(wq)
        bpr = bytes_per_row(codec, w.shape[1])
        return wq.reshape(w.shape[0], bpr)

    n = 0
    for layer in range(64):
        if f"blk.{layer}.ssm_a" not in gmap:
            continue
        repl = {}
        for mod, gleaf in GGUF_T.items():
            gname = f"blk.{layer}.{gleaf}.weight"
            key = f"language_model.model.layers.{layer}.linear_attn.{mod}.weight"
            codec = per_tensor[key.removesuffix(".weight")]
            w = gguf_deq(gname)
            if mod == "in_proj_qkv":
                w = np.concatenate([w[:4096], heads_to_hf(w[4096:])], axis=0)
            elif mod in ("in_proj_z", "in_proj_a", "in_proj_b"):
                w = heads_to_hf(w)
            elif mod == "out_proj":
                w = heads_to_hf(w.T).T
            repl[key] = encode(w, codec, gname)
            repl[key.removesuffix(".weight") + ".scales"] = mx.zeros((1,), mx.uint8)

        A = gguf_deq(f"blk.{layer}.ssm_a").flatten()
        A_hf = A[head_perm_inv()]
        repl[f"language_model.model.layers.{layer}.linear_attn.A_log"] = \
            mx.array(np.log(-A_hf), mx.float32)
        dt = gguf_deq(f"blk.{layer}.ssm_dt.bias").flatten()
        repl[f"language_model.model.layers.{layer}.linear_attn.dt_bias"] = \
            mx.array(dt[head_perm_inv()], mx.float32)
        conv = gguf_deq(f"blk.{layer}.ssm_conv1d.weight").T  # (ch, kernel)
        conv = np.concatenate([conv[:4096], heads_to_hf(conv[4096:])], axis=0)
        repl[f"language_model.model.layers.{layer}.linear_attn.conv1d.weight"] = \
            mx.array(np.ascontiguousarray(conv), mx.bfloat16).reshape(10240, 4, 1)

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
        n += len(repl)
        if (layer + 1) % 8 == 0:
            print(f"  layer {layer+1}/64 ({time.time()-t0:.0f}s)", flush=True)
    print(f"patched {n} arrays in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
