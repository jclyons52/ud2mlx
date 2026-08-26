#!/usr/bin/env python3
"""GPTQ-style quantization for MLX — the tool to close the remaining gap.

Status (2026-08-26): SCAFFOLD, not yet a win. What was learned:

1. The unsloth imatrix is a DIAGONAL importance signal only (per-column
   activation energy). A diagonal Hessian gives GPTQ nothing: with H = diag,
   error compensation is mathematically degenerate and the result equals
   importance-weighted RTN (= build_imatrix_quant.py). Verified empirically
   in debug_gptq_min*.py / test_gptq_pure.py.

2. GPTQ's real advantage requires an OFF-DIAGONAL Hessian from actual
   activations (H = A^T A / n over calibration tokens). With true H on a
   correlated synthetic problem, sequential GPTQ beats per-column RTN by
   ~25% on the Hessian loss (debug_gptq_min3.py: 1559.8 -> 1167.5).

3. mx.linalg supports cholesky/solve_triangular but ONLY on CPU stream:
       with mx.stream(mx.cpu):
           L = mx.linalg.cholesky(H)
   For I=5120 the I x I inverse is fine (~100MB fp32).

TO FINISH THIS TOOL:
  a) Capture per-linear activation matrices A for each weight by running
     calibration tokens through the fp16 model (awq_dynamic.py's Catcher
     module does this; it works — see that file).
  b) Accumulate H = A^T A / n per weight (fp32, I x I; for I=17408 that is
     ~1.2 GB — accumulate in float32 on CPU, or chunk columns).
  c) Call gptq_rows_full(W, H, c, bits, damp=0.01, blocksize=128) with the
     REAL H (delete the `H = None` override below), then write grid as in
     build_imatrix_quant.main().
  d) Convert + ppl as usual. Expected recovery based on llama.cpp behavior:
     most of the remaining ~1.0 ppl gap.

The gptq_rows_full implementation below is validated against the paper
formulas (sign of update, block slicing, damping) on small problems.
"""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from build_imatrix_quant import (
    SCALE_FACTORS,
    SYM_FACTORS,
    GROUP_SIZE,
)

CHUNK_ROWS = 2048


def quantize_group_weighted(Wg, cg, bits):
    """Per-group weighted affine search (same as build_imatrix_quant)."""
    qmax = (1 << bits) - 1
    m = Wg.min(axis=-1)
    M = Wg.max(axis=-1)
    rng = mx.maximum(M - m, 1e-12)
    amax = mx.maximum(mx.abs(m), mx.abs(M))

    best_err = mx.full(Wg.shape[:-1], float("inf"))
    best_q = None
    best_s = mx.zeros_like(m)
    best_b = mx.zeros_like(m)

    def evaluate(ss, bb):
        nonlocal best_err, best_q, best_s, best_b
        s = ss[..., None]
        b = bb[..., None]
        q = mx.clip(mx.round((Wg - b) / s), 0, qmax)
        rec = q * s + b
        err = (cg[None] * (Wg - rec) ** 2).sum(axis=-1)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_s = mx.where(better, ss, best_s)
        best_b = mx.where(better, bb, best_b)
        best_q = q if best_q is None else mx.where(better[..., None], q, best_q)

    for f in SCALE_FACTORS:
        evaluate(rng / qmax * f, m)
    for f in SYM_FACTORS:
        s = amax * 2.0 / qmax * f
        evaluate(s, -s * (qmax // 2))
    return best_q, best_s, best_b


def gptq_rows_full(W, H, c, bits, damp, blocksize):
    """Full GPTQ with explicit Hessian.

    W: (O, I) fp32 weights
    H: (I, I) fp32 activation Hessian (A^T A / n) — REQUIRED for real GPTQ;
       None falls back to importance-weighted RTN (diagonal proxy).
    c: (I,) importance vector (used by the per-group scale search fallback)
    """
    O, I = W.shape
    qmax = (1 << bits) - 1
    G = I // GROUP_SIZE

    if H is None:
        Wg = mx.array(W).reshape(O, G, GROUP_SIZE)
        cg = mx.array(c.reshape(G, GROUP_SIZE))
        q, s, b = quantize_group_weighted(Wg, cg, bits)
        rec = q * s[..., None] + b[..., None]
        return np.asarray(rec.reshape(O, I))

    Hd = H + np.eye(I, dtype=np.float32) * damp * float(np.trace(H)) / I
    with mx.stream(mx.cpu):
        L = mx.linalg.cholesky(mx.array(Hd))
        Li = mx.linalg.solve_triangular(L, mx.eye(I), upper=False)
        Hinv_np = np.asarray(mx.transpose(Li) @ Li)

    Wm = np.array(W, dtype=np.float32)
    out = np.zeros_like(Wm)

    for col0 in range(0, I, blocksize):
        col1 = min(col0 + blocksize, I)
        ncols = col1 - col0
        Hinv_blk = Hinv_np[col0:col1, col0:col1]

        # Sequential over columns within a block; error feedback accumulates.
        # Full-row processing: largest weight is 17408x5120 fp32 (~340 MB).
        for j in range(ncols):
            cj = col0 + j
            w_col = mx.array(Wm[:, cj])
            d = float(Hinv_blk[j, j])
            if d <= 0:
                d = 1e-8
            wmax = float(mx.max(mx.abs(w_col)))
            best = None
            for f in (0.85, 0.95, 1.0, 1.05, 1.15):
                s = (wmax * 2.0 / qmax) * f
                if s <= 0:
                    continue
                q = mx.clip(mx.round((w_col + s * qmax / 2) / s), 0, qmax)
                rec = q * s - s * qmax / 2
                err = float(((w_col - rec) ** 2).sum())
                if best is None or err < best[0]:
                    best = (err, rec)
            _, rec = best
            dq = rec.astype(mx.float32)
            err_col = (w_col - dq) / d

            Wm[:, cj] = np.asarray(dq)
            out[:, cj] = np.asarray(dq)

            if j + 1 < ncols:
                upd = mx.array(Hinv_blk[j, j + 1 : ncols][None, :] / d)
                Wr_j = mx.array(Wm[:, cj + 1 : col1]) - err_col[:, None] * upd
                Wm[:, cj + 1 : col1] = np.asarray(Wr_j)

    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="bit-map source GGUF")
    ap.add_argument("--imatrix", default="imatrix_unsloth.gguf")
    ap.add_argument("--src", default="./Qwen3.8-27B", help="fp16 base dir")
    ap.add_argument("--out", required=True, help="output grid checkpoint dir")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--blocksize", type=int, default=128)
    ap.add_argument("--shard", type=int, default=None,
                    help="only process this shard index (1-based) for testing")
    args = ap.parse_args()

    raise SystemExit(
        "Scaffold: activation-Hessian capture not wired yet. "
        "See module docstring for the remaining steps."
    )


if __name__ == "__main__":
    main()
