#!/usr/bin/env python3
"""Repair shard 1 of the kq-direct build (lost to a lazy-save self-truncate).

Reproduces the builder's deterministic row order + greedy 2GiB sharding,
re-encodes ONLY the tensors that belong to shard 1, and writes via temp
file + atomic replace.
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_kquant import quantize as kq_encode
from mlx_kquant.imatrix import load_imatrix
from mlx_kquant.nn import bytes_per_row

sys.path.insert(0, str(Path(__file__).parent / "src" / "ud2mlx"))
from direct_kquant_q2 import (  # noqa: E402
    BASE_DIR, GGUF_MAP_JSON, IMATRIX_PATH, OUT_DIR, SRC_CONFIG_DIR,
    gguf_to_hf_name, mlx_key, head_perm_inv,
)

def build_rows():
    """Same iteration order as direct_kquant_q2.main: base shard files in
    sorted order, safetensors key order within each."""
    gguf_map = json.load(open(GGUF_MAP_JSON))
    CODEC_NAME = {
        "Q2_K": "q2_k", "Q3_K": "q3_k", "Q4_K": "q4_k", "Q5_K": "q5_k",
        "Q6_K": "q6_k", "Q8_0": "q8_0", "IQ1_S": "iq1_s", "IQ1_M": "iq1_m",
        "IQ2_XXS": "iq2_xxs", "IQ2_XS": "iq2_xs", "IQ2_S": "iq2_s",
        "IQ3_XXS": "iq3_xxs", "IQ3_S": "iq3_s", "IQ4_XS": "iq4_xs",
    }
    codec_by_hf = {}
    for gname, ttype in gguf_map.items():
        hf = gguf_to_hf_name(gname)
        if hf is not None:
            codec_by_hf[hf] = CODEC_NAME.get(ttype)
    rows = []  # (hf_name, key, codec, nbytes)
    for sf in sorted(BASE_DIR.glob("model-*.safetensors")):
        d = mx.load(str(sf))
        for hf_name in list(d):
            if not hf_name.startswith(("model.language_model.", "lm_head.")):
                continue
            key = mlx_key(hf_name)
            codec = codec_by_hf.get(hf_name, "?")
            assert codec != "?", hf_name
            if codec is None:
                # approx bytes of aux tensor from the base
                nb = int(d[hf_name].nbytes)
                rows.append((hf_name, key + ".weight", None, nb))
            else:
                shp = d[hf_name].shape
                bpr = bytes_per_row(codec, shp[1])
                rows.append((hf_name, key + ".weight", codec, shp[0] * bpr))
                rows.append((hf_name, key + ".scales", None, 1))
        del d
    return rows


def greedy_shards(rows, target=2 * 2**30):
    shards, cur, cur_bytes = [], [], 0
    for item in rows:
        nb = item[3]
        if cur and cur_bytes + nb > target:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(item)
        cur_bytes += nb
    if cur:
        shards.append(cur)
    return shards


def main():
    t0 = time.time()
    # verify shard1 is the broken one, others load
    for f in sorted(OUT_DIR.glob("model-*.safetensors")):
        try:
            d = mx.load(str(f))
            n = len(d)
        except Exception as e:
            print(f"{f.name}: BROKEN ({e})")
            continue
        print(f"{f.name}: ok ({n} tensors)")
        del d

    rows = build_rows()
    shards = greedy_shards(rows)
    # total shards must be 5 to match existing numbering
    assert len(shards) == 5, f"shard count changed: {len(shards)}"
    shard1 = shards[0]
    print(f"shard 1 has {len(shard1)} entries "
          f"({sum(x[3] for x in shard1)/2**30:.2f} GiB)")

    P = head_perm_inv()
    raw_im = load_imatrix(IMATRIX_PATH)
    imp_by_hf = {}
    for gname, vec in raw_im.items():
        hf = gguf_to_hf_name(gname)
        if hf is None:
            continue
        v = np.asarray(vec, dtype=np.float32)
        if hf.endswith("linear_attn.out_proj.weight"):
            # out_proj imatrix: gguf tiled head order -> hf grouped order.
            # (The condition used to test ".ssm_out." in the HF name, which
            # never matches — these keys are linear_attn.out_proj — so shard 1
            # was re-encoded with tiled-order importance weights while every
            # other shard used grouped order.)
            imp_by_hf[hf] = v.reshape(48, -1)[P].reshape(-1)
        else:
            imp_by_hf[hf] = v

    # group needed hf tensors (shard-1 keys only)
    need = {}
    for hf_name, key, codec, nb in shard1:
        need.setdefault(hf_name, []).append((key, codec))

    # load only base shards that contain needed tensors
    out = {}
    for sf in sorted(BASE_DIR.glob("model-*.safetensors")):
        d = mx.load(str(sf))
        hit = [k for k in d if k in need]
        for hf_name in hit:
            arr = d[hf_name]
            for key, codec in need[hf_name]:
                if key.endswith(".scales"):
                    out[key] = mx.zeros((1,), mx.uint8)
                    continue
                if codec is None:
                    if hf_name.endswith(("layernorm.weight", "q_norm.weight",
                                         "k_norm.weight")) or \
                       hf_name == "model.language_model.norm.weight":
                        a = mx.astype(arr, mx.bfloat16) + 1
                    elif hf_name.endswith("linear_attn.norm.weight"):
                        a = mx.astype(arr, mx.bfloat16)
                    elif hf_name.endswith("linear_attn.conv1d.weight"):
                        a = mx.astype(arr, mx.bfloat16).transpose(0, 2, 1)
                    elif hf_name.endswith(("A_log", "dt_bias")):
                        a = mx.astype(arr, mx.float32)
                        # bare param: strip .weight
                        key = key[:-len(".weight")]
                    else:
                        raise ValueError(hf_name)
                    out[key] = a
                else:
                    w = mx.astype(arr, mx.float32)
                    imp = imp_by_hf.get(hf_name)
                    imp_arg = mx.array(imp) if imp is not None else None
                    wq, _ = kq_encode(w, codec, imatrix=imp_arg)
                    mx.eval(wq)
                    n_out = w.shape[0]
                    bpr = bytes_per_row(codec, w.shape[1])
                    assert wq.nbytes == n_out * bpr
                    out[key] = wq.reshape(n_out, bpr)
                    out[key + ".scales"] = mx.zeros((1,), mx.uint8)
                    print(f"  enc {hf_name} [{codec}] "
                          f"({time.time()-t0:.0f}s)")
        del d

    tmp = OUT_DIR / "model-00001-of-00005.safetensors.tmp"
    mx.save_safetensors(str(tmp), out)
    os.replace(tmp, OUT_DIR / "model-00001-of-00005.safetensors")
    print(f"repaired shard 1: {len(out)} arrays in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()