#!/usr/bin/env python3
"""Small-scale test: does gptq_rows_full beat weighted RTN when a real
activation matrix provides an off-diagonal Hessian?"""
import time

import mlx.core as mx
import numpy as np

from build_imatrix_quant import weighted_quantize
from gptq_quantize import gptq_rows_full

rng = np.random.default_rng(0)
O, I = 256, 512  # 8 groups of 64

# correlated activations -> non-diagonal Hessian
A = rng.standard_normal((4096, I)).astype(np.float32)
mixing = rng.standard_normal((I, I)).astype(np.float32) * 0.15 + np.eye(I, dtype=np.float32)
A = A @ mixing
H = A.T @ A / A.shape[0]
c = (A ** 2).sum(axis=0).astype(np.float64)  # importance = column energy
c = c + 1e-6

# weights correlated to activations so compensation matters
W = (rng.standard_normal((O, I)) @ mixing * 0.05).astype(np.float32)
W_mx = mx.array(W).astype(mx.bfloat16)

bits = 4

# --- baseline: imatrix-weighted RTN ---
t0 = time.time()
grid_rtn = weighted_quantize(W_mx, bits, c)
t_rtn = time.time() - t0

# --- GPTQ ---
t0 = time.time()
grid_gptq = gptq_rows_full(W, H, c, bits, damp=0.01, blocksize=128)
t_gptq = time.time() - t0


def w_mse(grid):
    g = mx.array(grid).astype(mx.float32)
    return float(((g - mx.array(W)) ** 2 @ mx.array(c / c.sum())).mean())

def act_mse(grid):
    # the metric that matters: output error on real activations
    g = mx.array(grid).astype(mx.float32)
    D = g - mx.array(W)
    return float(((D @ mx.array(A.T)) ** 2).mean())

print(f"weighted-RTN: weight-mse {w_mse(grid_rtn):.6f}  act-mse {act_mse(grid_rtn):.6f}  ({t_rtn:.1f}s)")
print(f"GPTQ:         weight-mse {w_mse(grid_gptq):.6f}  act-mse {act_mse(grid_gptq):.6f}  ({t_gptq:.1f}s)")
