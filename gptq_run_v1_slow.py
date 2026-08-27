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
  This matches GPTQ's "static scales" variant; the grid trick then requires
  per-column scales to be exactly representable, which they are (each
  column's dequantized values are q*s for one s).
- Hinv is GLOBAL (not blocked): updates apply to all remaining columns,
  weighted by the full inverse Hessian row. Blocking only batches the
  cholesky solve for numerical stability; we use the global matrix.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from build_imatrix_quant import build_maps

BLOCK = 128


def gptq_grid(W: np.ndarray, H: np.ndarray, bits: int, damp: float) -> np.ndarray:
    """Sequential GPTQ on one weight. W (O,I) fp32; H (I,I) fp32 PSD."""
    O, I = W.shape
    qmax = 1 << bits  # codes 0..qmax-1, symmetric around zero via offset

    Hd = H + np.eye(I, dtype=np.float32) * damp * float(np.trace(H)) / I
    with mx.stream(mx.cpu):
        Lm = mx.linalg.cholesky(mx.array(Hd))
        Li = mx.linalg.solve_triangular(Lm, mx.eye(I), upper=False)
        Hinv = np.asarray(mx.transpose(Li) @ Li)

    # per-column scale from original range; symmetric grid
    half = qmax // 2  # codes in [-half, half]
    s = np.abs(W).max(axis=0) / half
    s = np.maximum(s.astype(np.float32), 1e-12)

    Wm = W.copy()
    out = np.zeros_like(W)

    for c0 in range(0, I, BLOCK):
        c1 = min(c0 + BLOCK, I)
        for j in range(c0, c1):
            d = max(float(Hinv[j, j]), 1e-10)
            w = mx.array(Wm[:, j])
            sj = mx.array(s[j])
            q = mx.clip(mx.round(w / sj), -half, half)
            rec = q * sj
            err = (w - rec) / d
            Wm[:, j] = np.asarray(rec)
            out[:, j] = np.asarray(rec)
            k = I - j - 1
            if k > 0:
                row = mx.array(Hinv[j, j + 1 :])
                Wm[:, j + 1 :] -= np.asarray(err)[:, None] * np.asarray(row)[None, :]

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="bit-map source GGUF")
    ap.add_argument("--hesseans", default="./hesseans-test")
    ap.add_argument("--src", default="./Qwen3.8-27B")
    ap.add_argument("--out", required=True, help="output grid checkpoint dir")
    ap.add_argument("--damp", type=float, default=0.01)
    args = ap.parse_args()

    bits_by_hf, _, _ = build_maps()
    meta = json.load(open(Path(args.hesseans) / "meta.json"))

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_names = sorted(p.name for p in src_dir.glob("model-*.safetensors"))
    print(f"{len(shard_names)} shards")

    for sn in shard_names:
        dst = out_dir / sn
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip {sn}")
            continue
        d = mx.load(str(src_dir / sn))
        res = {}
        n_q = 0
        for key, arr in d.items():
            lookup = key.replace("model.language_model.", "model.", 1) \
                if key.startswith("model.language_model.") else key
            # bits map keys carry ".weight"; hessian meta keys don't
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
        print(f"wrote {sn}: {n_q} gptq weights", flush=True)


if __name__ == "__main__":
    main()
