#!/usr/bin/env python3
"""GPTQ with REAL activation Hessians -> bf16 grid checkpoint.

Reads Hessians captured by capture_hessians.py (H = A^T A / n per weight),
runs sequential GPTQ error feedback, writes the dequantized result as a
bf16 grid checkpoint for convert_gguf_to_mlx.py.

Pipeline:
    1. python capture_hessians.py --n-seq 4 --seq-len 512 --out ./hesseans
    2. python gptq_run.py --gguf <bits-map.gguf> --hesseans ./hesseans \
           --out ./grid-gptq
    3. python convert_gguf_to_mlx.py --gguf <bits-map.gguf> \
           --match-source-quants --hf-path ./grid-gptq --mlx-out mlx-<name>

Design notes:
- Per-COLUMN scales (from the original weight range), not per-group: group
  scales would be invalidated by error feedback updates to later columns.
- Hinv is GLOBAL: updates apply to all remaining columns via the full
  inverse-Hessian row.
- v2 speedups (same math as v1, verified equal on test_gptq_real):
  * pure numpy inner loop (no MX graph churn per column)
  * error update to remaining columns computed for the whole block at once
    (block-diagonal trick): within a block, updates are still sequential,
    but expressed as one matmul against the strict lower triangle of the
    Hinv block, exactly like GPTQ's official implementation.
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from build_imatrix_quant import build_maps

BLOCK = 128


def gptq_grid(W: np.ndarray, H: np.ndarray, bits: int, damp: float) -> np.ndarray:
    """Sequential GPTQ on one weight. W (O,I) fp32; H (I,I) fp32 PSD."""
    O, I = W.shape
    qmax = 1 << bits

    Hd = H + np.eye(I, dtype=np.float32) * damp * float(np.trace(H)) / I
    with mx.stream(mx.cpu):
        Lm = mx.linalg.cholesky(mx.array(Hd))
        Li = mx.linalg.solve_triangular(Lm, mx.eye(I), upper=False)
        Hinv = np.asarray(mx.transpose(Li) @ Li)

    # per-column scale from original range; symmetric grid
    half = qmax // 2
    s = np.abs(W).max(axis=0) / half
    s = np.maximum(s.astype(np.float32), 1e-12)

    Wm = W.copy()
    out = np.zeros_like(W)

    for c0 in range(0, I, BLOCK):
        c1 = min(c0 + BLOCK, I)
        nblk = c1 - c0
        Hb = Hinv[c0:c1, c0:c1]

        # GPTQ paper: quantize column j with scale s_j, then
        #   err_j = (w_j - q_j) / Hinv[j,j]
        #   W[:, j+1:] -= err_j outer Hinv[j, j+1:]
        # Doing this sequentially inside the block is equivalent to:
        #   Q_blk[j] = round((W_blk + sum_{k<j} Q_blk[k]*Hb[k,:]/Hb[k,k]
        #                     - corrections) / s)
        # The official implementation unrolls it with a triangular matmul:
        #   E = zeros(nblk, O); for j: E[j] = (w_j - q_j)/d_j
        #   after each step, remaining cols get -E[j] @ Hb[j, j+1:]
        # Vectorized form (identical result):
        #   process columns in order, but batch the propagation at the end
        #   of the block using the strictly-lower-triangular part of Hinv.
        d_diag = np.maximum(np.diag(Hb).copy(), 1e-10)  # (nblk,)
        inv_d = 1.0 / d_diag

        Wblk = Wm[:, c0:c1]  # view, updated in place
        Q = np.zeros_like(Wblk)
        E = np.zeros_like(Wblk)  # errors, row j = err of column c0+j

        for j in range(nblk):
            w = Wblk[:, j]
            sj = s[c0 + j]
            q = np.clip(np.round(w / sj), -half, half)
            rec = q * sj
            e = (w - rec) * inv_d[j]
            Q[:, j] = rec
            E[:, j] = e
            if j + 1 < nblk:
                # immediate in-block compensation (sequential dependency)
                Wblk[:, j + 1 :] -= np.outer(e, Hb[j, j + 1 :])

        Wm[:, c0:c1] = Q
        out[:, c0:c1] = Q

        # cross-block propagation: every column j in this block pushed its
        # error into ALL later columns; batch it as one matmul
        if c1 < I:
            # total update for later columns =
            #   -sum_j E[:,j] outer Hinv[c0+j, c1:]  ==  -(E @ Hinv[c0:c1, c1:])
            corr = E @ Hinv[c0:c1, c1:]
            Wm[:, c1:] -= corr

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="bit-map source GGUF")
    ap.add_argument("--hesseans", default="./hesseans-test")
    ap.add_argument("--src", default="./Qwen3.8-27B")
    ap.add_argument("--out", required=True, help="output grid checkpoint dir")
    ap.add_argument("--damp", type=float, default=0.01)
    args = ap.parse_args()

    # bits map MUST come from the --gguf being built for, not the hardcoded
    # default (which is the Q4_K_M map). The grid's per-tensor bit-width has
    # to match what the later --match-source-quants convert will use.
    bits_by_hf, _, _ = build_maps(gguf_path=args.gguf)
    meta = json.load(open(Path(args.hesseans) / "meta.json"))

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_names = sorted(p.name for p in src_dir.glob("model-*.safetensors"))
    print(f"{len(shard_names)} shards", flush=True)

    for sn in shard_names:
        dst = out_dir / sn
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip {sn}", flush=True)
            continue
        t_shard = time.time()
        d = mx.load(str(src_dir / sn))
        res = {}
        n_q = 0
        for key, arr in d.items():
            lookup = key.replace("model.language_model.", "model.", 1) \
                if key.startswith("model.language_model.") else key
            bits = bits_by_hf.get(lookup)
            hf_key = lookup.removesuffix(".weight")
            fname = meta["weights"].get(hf_key)
            if fname and bits and arr.ndim == 2:
                H = np.load(Path(args.hesseans) / fname).astype(np.float32)
                W = np.asarray(arr.astype(mx.float32), dtype=np.float32)
                assert H.shape == (W.shape[1], W.shape[1]), (key, H.shape, W.shape)
                grid = gptq_grid(W, H, bits, args.damp)
                res[key] = mx.array(grid).astype(mx.bfloat16)
                n_q += 1
            else:
                res[key] = arr
        mx.save_safetensors(str(dst), res)
        print(f"wrote {sn}: {n_q} gptq weights ({time.time()-t_shard:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
