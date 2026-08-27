#!/usr/bin/env python3
"""Verify gptq_run_v2.gptq_grid == v1 result (same math, faster)."""
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, ".")
from gptq_quantize import quantize_group_weighted  # noqa: E402  (unused, sanity)
import importlib.util

spec1 = importlib.util.spec_from_file_location("g1", "gptq_run.py")
# can't import gptq_run (it's v2 now). Inline v1 logic instead:
def gptq_v1(W, H, bits, damp):
    O, I = W.shape
    qmax = 1 << bits
    Hd = H + np.eye(I, dtype=np.float32) * damp * float(np.trace(H)) / I
    with mx.stream(mx.cpu):
        Lm = mx.linalg.cholesky(mx.array(Hd))
        Li = mx.linalg.solve_triangular(Lm, mx.eye(I), upper=False)
        Hinv = np.asarray(mx.transpose(Li) @ Li)
    half = qmax // 2
    s = np.abs(W).max(axis=0) / half
    s = np.maximum(s.astype(np.float32), 1e-12)
    Wm = W.copy()
    out = np.zeros_like(W)
    for j in range(I):
        d = max(float(Hinv[j, j]), 1e-10)
        w = mx.array(Wm[:, j])
        sj = mx.array(s[j])
        q = mx.clip(mx.round(w / sj), -half, half)
        rec = q * sj
        err = (w - rec) / d
        Wm[:, j] = np.asarray(rec)
        out[:, j] = np.asarray(rec)
        if j + 1 < I:
            row = mx.array(Hinv[j, j + 1:])
            Wm[:, j + 1:] -= np.asarray(err)[:, None] * np.asarray(row)[None, :]
    return out

from gptq_run_v2 import gptq_grid as gptq_v2

rng = np.random.default_rng(7)
O, I = 512, 1024
A = rng.standard_normal((4096, I)).astype(np.float32)
mix = rng.standard_normal((I, I)).astype(np.float32) * 0.15 + np.eye(I, dtype=np.float32)
A = A @ mix
H = (A.T @ A / A.shape[0]).astype(np.float32)
W = (rng.standard_normal((O, I)) @ mix * 0.05).astype(np.float32)

t0 = time.time()
r1 = gptq_v1(W, H, 4, 0.01)
t1 = time.time() - t0
t0 = time.time()
r2 = gptq_v2(W, H, 4, 0.01)
t2 = time.time() - t0

diff = float(np.abs(r1 - r2).max())
print(f"v1: {t1:.1f}s | v2: {t2:.1f}s | speedup {t1/t2:.1f}x")
print(f"max abs diff v1 vs v2: {diff:.6f}")
print("MATCH" if diff < 5e-4 else "MISMATCH - DO NOT USE v2")


def hess_loss(Q):
    D = Q - W
    return float((D @ H @ D.T).sum())


print(f"hess-loss v1 {hess_loss(r1):.1f} | v2 {hess_loss(r2):.1f}")
