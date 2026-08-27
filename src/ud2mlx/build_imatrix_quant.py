#!/usr/bin/env python3
"""Imatrix-weighted quantization -> bf16 "grid" checkpoint -> RTN convert.

Reads unsloth's imatrix_unsloth.gguf (per-column activation importance),
computes per-group importance-weighted affine quant (scale+bias search),
writes the dequantized grid back as bf16 weights, then the normal RTN
convert reproduces it losslessly (grid is exactly representable).

Produces: mlx-Qwen3.8-27B-UD-Q4_K_M-imatrix/ (via convert_gguf_to_mlx.py).
"""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGUFReader

from .convert_gguf_to_mlx import GGUF_TYPE_BITS
from .dequant_gguf_to_hf import map_name

SRC_DIR = Path("./Qwen3.8-27B")
GRID_DIR = Path("./Qwen3.8-27B-imatrix-grid")
IMATRIX_PATH = "./imatrix_unsloth.gguf"
GGUF_PATH = "./Qwen3.8-27B-UD-Q4_K_M.gguf"
GROUP_SIZE = 64

# candidate search grid
SCALE_FACTORS = np.geomspace(0.55, 1.45, 19).tolist()
SYM_FACTORS = np.geomspace(0.8, 1.3, 13).tolist()


def build_maps(gguf_path: str | None = None):
    # bits per hf weight (from GGUF quant types)
    reader = GGUFReader(gguf_path or GGUF_PATH, "r")
    bits_by_hf = {}
    for t in reader.tensors:
        hf = map_name(t.name)
        if hf is None:
            continue
        b = GGUF_TYPE_BITS.get(t.tensor_type.name)
        if b is not None:
            bits_by_hf[hf] = b
    # importance per hf weight (from imatrix)
    imp_reader = GGUFReader(IMATRIX_PATH, "r")
    imp_by_hf = {}
    counts_by_hf = {}
    for t in imp_reader.tensors:
        if t.name.endswith(".in_sum2"):
            hf = map_name(t.name[: -len(".in_sum2")])
            if hf is not None:
                imp_by_hf[hf] = np.asarray(t.data, dtype=np.float64)
        elif t.name.endswith(".counts"):
            hf = map_name(t.name[: -len(".counts")])
            if hf is not None:
                counts_by_hf[hf] = float(np.asarray(t.data, dtype=np.float64).reshape(-1)[0])
    return bits_by_hf, imp_by_hf, counts_by_hf


def weighted_quantize(W_bf16, bits, c, return_params=False):
    """Return dequantized grid W_fake (bf16) via importance-weighted search.

    Processes row-chunks with explicit mx.eval to bound memory (the naive
    lazy version accumulated multi-GB graphs and got OOM-killed).
    """
    qmax = (1 << bits) - 1
    W = W_bf16.astype(mx.float32)
    O, I = W.shape
    G = I // GROUP_SIZE
    cg = mx.array(c.reshape(G, GROUP_SIZE), dtype=mx.float32)  # (G,64)

    out = mx.zeros((O, I), dtype=mx.bfloat16)
    params = []
    CHUNK = 2048
    for r0 in range(0, O, CHUNK):
        r1 = min(r0 + CHUNK, O)
        Wg = W[r0:r1].reshape(r1 - r0, G, GROUP_SIZE)
        m = Wg.min(axis=-1)
        M = Wg.max(axis=-1)
        rng = mx.maximum(M - m, 1e-12)

        best_err = mx.full((r1 - r0, G), float("inf"))
        best_q = None
        best_s = mx.zeros((r1 - r0, G))
        best_b = mx.zeros((r1 - r0, G))

        def evaluate(ss, bb):
            nonlocal best_err, best_q, best_s, best_b
            s = ss[..., None]
            b = bb[..., None]
            q = mx.round((Wg - b) / s)
            q = mx.clip(q, 0, qmax)
            rec = q * s + b
            err = (cg[None] * (Wg - rec) ** 2).sum(axis=-1)
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_s = mx.where(better, ss, best_s)
            best_b = mx.where(better, bb, best_b)
            best_q = q if best_q is None else mx.where(better[..., None], q, best_q)

        for f in SCALE_FACTORS:
            evaluate(rng / qmax * f, m)
        amax = mx.maximum(mx.abs(m), mx.abs(M))
        for f in SYM_FACTORS:
            s = amax * 2.0 / qmax * f
            evaluate(s, -s * (qmax // 2))

        mx.eval(best_err, best_s, best_b, best_q)
        rec = best_q * best_s[..., None] + best_b[..., None]
        out[r0:r1] = rec.reshape(r1 - r0, I).astype(mx.bfloat16)
        params.append((best_q.astype(mx.uint8),
                       best_s.astype(mx.bfloat16),
                       best_b.astype(mx.bfloat16)))
        mx.eval(out[r0:r1], *params[-1])
    if return_params:
        return out, params
    return out


def main(argv=None):
    import argparse

    global GRID_DIR, IMATRIX_PATH
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", default=GGUF_PATH,
                    help="bit-map source GGUF (default: %(default)s)")
    ap.add_argument("--imatrix", default=IMATRIX_PATH)
    ap.add_argument("--out", default=str(GRID_DIR))
    args = ap.parse_args(argv)

    IMATRIX_PATH = args.imatrix
    GRID_DIR = Path(args.out)
    bits_by_hf, imp_by_hf, counts_by_hf = build_maps(args.gguf)
    print(f"bits map: {len(bits_by_hf)} weights; imatrix: {len(imp_by_hf)} weights")

    shard_names = sorted(p.name for p in SRC_DIR.glob("model-*.safetensors"))
    print(f"{len(shard_names)} shards")

    GRID_DIR.mkdir(exist_ok=True)
    n_quant = 0
    for sn in shard_names:
        dst = GRID_DIR / sn
        src_size = (SRC_DIR / sn).stat().st_size
        # resume: skip shards already written completely
        if dst.exists() and dst.stat().st_size > 0 and dst.stat().st_size != src_size:
            print(f"skip {sn} (already done)")
            continue
        d = mx.load(str(SRC_DIR / sn))
        out = {}
        for key, arr in d.items():
            # checkpoint nests LLM weights under "model.language_model."; our
            # maps use "model." directly. Rewrite for lookup.
            lookup = key
            if lookup.startswith("model.language_model."):
                lookup = "model." + lookup[len("model.language_model."):]
            if lookup in bits_by_hf and lookup in imp_by_hf and arr.ndim == 2:
                bits = bits_by_hf[lookup]
                c = imp_by_hf[lookup] / counts_by_hf[lookup]
                assert c.shape[0] == arr.shape[1], (key, c.shape, arr.shape)
                grid = weighted_quantize(arr, bits, c)
                out[key] = grid
                n_quant += 1
                print(f"  {key}: {bits}b {tuple(arr.shape)} -> grid")
            else:
                out[key] = arr
        mx.save_safetensors(str(GRID_DIR / sn), out)
        print(f"wrote {sn}")

    # copy config/index/tokenizer
    for name in [
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ]:
        s = SRC_DIR / name
        if s.exists():
            shutil.copy2(s, GRID_DIR / name)
    print(f"quantized {n_quant} weights -> {GRID_DIR}")


if __name__ == "__main__":
    main()
