#!/usr/bin/env python3
"""Validate gptq_run.gptq_grid against plain RTN on a real captured Hessian.

Compares activation-weighted output error (the thing GPTQ minimizes) for:
  - RTN per-column (no feedback)
  - GPTQ with the real H
on one actual weight from layer 16.
"""
import json

import mlx.core as mx
import numpy as np

from build_imatrix_quant import build_maps
from gptq_run import gptq_grid

bits_by_hf, _, _ = build_maps()
meta = json.load(open("hesseans-test/meta.json"))

KEY = "model.layers.16.mlp.gate_proj"
bits = bits_by_hf[KEY + ".weight"] if KEY + ".weight" in bits_by_hf else bits_by_hf[KEY]
H = np.load("hesseans-test/" + meta["weights"][KEY]).astype(np.float32)

# find weight in shards
W = None
for sn in ["model-00006-of-00018.safetensors", "model-00007-of-00018.safetensors"]:
    d = mx.load("./Qwen3.8-27B/" + sn)
    k = "model.language_model." + KEY.replace("model.", "", 1) + ".weight"
    if k in d:
        W = np.asarray(d[k].astype(mx.float32), dtype=np.float32)[:256]  # first 256 rows only
        break
assert W is not None, "weight not found"

half = (1 << bits) // 2
s = np.abs(W).max(axis=0) / half

# RTN
Q_rtn = np.clip(np.round(W / s), -half, half) * s

# GPTQ (full rows would be slow for demo; use all rows here anyway)
Q_gptq = gptq_grid(W, H, bits, damp=0.01)


def act_loss(Q):
    D = Q - W
    return float((D @ H @ D.T).sum())


print(f"bits={bits}")
print(f"RTN : hess-loss {act_loss(Q_rtn):.2f}")
print(f"GPTQ: hess-loss {act_loss(Q_gptq):.2f}")
