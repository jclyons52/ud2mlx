#!/usr/bin/env python3
"""Isolate: does the Hessian-proxy (diagonal of A^T A) even match the
importance vector c? And does GPTQ beat RTN on the ACTIVATION metric when
H is exact and quantization is per-column symmetric (no group scales)?

If GPTQ can't win here, the problem is structural (group-scale quantization
breaks column independence).
"""
import mlx.core as mx
import numpy as np

rng = np.random.default_rng(0)
O, I = 256, 512

A = rng.standard_normal((4096, I)).astype(np.float32)
mixing = rng.standard_normal((I, I)).astype(np.float32) * 0.15 + np.eye(I, dtype=np.float32)
A = A @ mixing
H = (A.T @ A / A.shape[0]).astype(np.float32)
c = (A ** 2).sum(axis=0).astype(np.float64)

# is diag(H) proportional to c?
print("corr(diag H, c):", np.corrcoef(np.diag(H), c)[0, 1])

W = (rng.standard_normal((O, I)) @ mixing * 0.05).astype(np.float32)

# pure per-column symmetric quantization, NO group scales:
qmax = 15.0
s_col = np.abs(W).max(axis=0) * 2.0 / qmax  # per-column scale from weight range
Q_rtn = np.round(W / s_col).clip(-8, 8) * s_col

def act_mse(Q):
    D = Q - W
    return float(((D @ A.T) ** 2).mean())

def hess_loss(Q):
    D = Q - W
    return float((D @ H @ D.T).sum())

# GPTQ with true H
Hd = H + np.eye(I) * 0.01
Hinv = np.linalg.inv(Hd)
Wm = W.copy()
Q_g = np.zeros_like(W)
for j in range(I):
    d = Hinv[j, j]
    w = Wm[:, j]
    # per-column scale re-derived after updates
    sc = np.abs(w).max() * 2.0 / qmax
    q = np.round(w / sc).clip(-8, 8) * sc
    e = (w - q) / d
    Q_g[:, j] = q
    if j + 1 < I:
        Wm[:, j + 1:] -= np.outer(e, Hinv[j, j + 1:])

print(f"RTN : act-mse {act_mse(Q_rtn):.4f} hess-loss {hess_loss(Q_rtn):.1f}")
print(f"GPTQ: act-mse {act_mse(Q_g):.4f} hess-loss {hess_loss(Q_g):.1f}")
