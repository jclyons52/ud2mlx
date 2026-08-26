#!/usr/bin/env python3
"""Final check: with strong correlation, does FULL sequential GPTQ beat
per-column RTN on the true Hessian loss? (This is the real claim.)"""
import numpy as np

rng = np.random.default_rng(3)
O, I = 50, 20
F = rng.standard_normal((I, 2)).astype(np.float32)
A = rng.standard_normal((500, 2)).astype(np.float32) @ F.T
H = (A.T @ A / 500).astype(np.float32) + np.eye(I, dtype=np.float32) * 0.01
Hinv = np.linalg.inv(H)
W = rng.standard_normal((O, I)).astype(np.float32)
s = 0.1

def loss(Q):
    D = Q - W
    return float((D @ H @ D.T).sum())

# RTN per column
Q_rtn = np.round(W / s).clip(-8, 8) * s

# GPTQ sequential (paper formula: W -= err * Hinv[j, j+1:] / d)
Wm = W.copy()
Q_g = np.zeros_like(W)
for j in range(I):
    d = Hinv[j, j]
    q = np.round(Wm[:, j] / s).clip(-8, 8) * s
    e = (Wm[:, j] - q) / d
    Q_g[:, j] = q
    if j + 1 < I:
        Wm[:, j + 1:] -= np.outer(e, Hinv[j, j + 1:])

print(f"RTN : {loss(Q_rtn):.2f}")
print(f"GPTQ: {loss(Q_g):.2f}")
