#!/usr/bin/env python3
"""GPTQ with real activation Hessians -> final MLX weights DIRECTLY.

Difference vs gptq_run.py (bf16-grid route):
- Per-GROUP affine (s, b) parameters are FIXED before feedback starts,
  chosen per group by an importance-weighted candidate search on the
  ORIGINAL weights (margin factors give headroom for feedback drift).
  The emitted packed codes/scales/biases are therefore exactly what the
  sequential pass produced -- zero convert/re-binning loss (see section
  17 of unsloth-mlx-quant.md).
- Sequential error-feedback core is identical to the validated
  gptq_run.py loop (paper GPTQ with lazy batched block propagation).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .build_imatrix_quant import GROUP_SIZE, build_maps
from .direct_quantize import pack_codes, transform_key

BLOCK = 128
SCALE_FACTORS = np.geomspace(0.7, 1.25, 7).tolist()


def choose_params(Wg, c_grp, bits):
    """Wg (chunk,G,gsize) fp32; c_grp (G,gsize). Returns s,b (chunk,G).

    Per-group candidate sweep, both asymmetric (range-based, min offset)
    and symmetric families, scored with the importance vector.
    """
    qmax = (1 << bits) - 1
    m = Wg.min(axis=-1)                    # (C,G)
    M = Wg.max(axis=-1)
    rng = np.maximum(M - m, 1e-12)
    cg = c_grp[None].astype(np.float32)     # (1,G,gsize)

    best_err = None
    best_s = None
    best_b = None
    rows = []

    def evaluate(ss, bb):
        nonlocal best_err, best_s, best_b
        q = np.clip(np.round((Wg - bb[..., None]) / ss[..., None]), 0, qmax)
        rec = q * ss[..., None] + bb[..., None]
        err = (cg * (Wg - rec) ** 2).sum(axis=-1)          # (C,G)
        if best_err is None:
            best_err, best_s, best_b = err, ss, bb
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, ss, best_s)
            best_b = np.where(better, bb, best_b)

    for f in SCALE_FACTORS:
        evaluate(rng / qmax * f, m)
    amax = np.maximum(np.abs(m), np.abs(M))
    for f in SCALE_FACTORS:
        s_sym = amax * 2.0 / qmax * f
        evaluate(s_sym, -s_sym * (qmax // 2))
    return best_s.astype(np.float32), best_b.astype(np.float32)


def gptq_direct(W, H, bits, damp, c):
    """Sequential GPTQ, fixed per-group affine. Returns codes (O,I) uint8,
    s/b (O,G) fp32."""
    O, I = W.shape
    G = I // GROUP_SIZE
    qmax = (1 << bits) - 1

    t0 = time.time()
    Hd = H.copy()
    Hd.flat[::I + 1] += damp * float(np.trace(Hd)) / I
    with mx.stream(mx.cpu):
        Lm = mx.linalg.cholesky(mx.array(Hd))
        del Hd
        Li = mx.linalg.solve_triangular(Lm, mx.eye(I), upper=False)
        del Lm
        Hinv = np.asarray(mx.transpose(Li) @ Li, dtype=np.float32)
        del Li
    mx.clear_cache()
    print(f"  hinv {time.time()-t0:.1f}s", flush=True)
    c2 = c.reshape(G, GROUP_SIZE).astype(np.float32)
    CH = 2048
    s_full = np.empty((O, G), dtype=np.float32)
    b_full = np.empty((O, G), dtype=np.float32)
    for r0 in range(0, O, CH):
        r1 = min(r0 + CH, O)
        s_r, b_r = choose_params(W[r0:r1].reshape(r1 - r0, G, GROUP_SIZE),
                                 c2, bits)
        s_full[r0:r1] = s_r
        b_full[r0:r1] = b_r
    print(f"  params {time.time()-t0:.1f}s", flush=True)
    codes = np.zeros((O, I), dtype=np.uint8)


    def col_params(j):
        g = j // GROUP_SIZE
        return s_full[:, g].copy(), b_full[:, g]

    Wm = W.copy()
    t1 = time.time()
    for c0 in range(0, I, BLOCK):
        c1 = min(c0 + BLOCK, I)
        nblk = c1 - c0
        Hb = Hinv[c0:c1, c0:c1]
        d_diag = np.maximum(np.diag(Hb).copy(), 1e-10)
        inv_d = 1.0 / d_diag

        Wblk = Wm[:, c0:c1]
        E = np.zeros_like(Wblk)

        for j in range(nblk):
            w = Wblk[:, j]
            sj, bj = col_params(c0 + j)
            q = np.clip(np.round((w - bj) / sj), 0, qmax)
            rec = q * sj + bj
            e = (w - rec) * inv_d[j]
            codes[:, c0 + j] = q
            E[:, j] = e
            if j + 1 < nblk:
                Wblk[:, j + 1:] -= np.outer(e, Hb[j, j + 1:])

        if c1 < I:
            corr = E @ Hinv[c0:c1, c1:]
            Wm[:, c1:] -= corr
    print(f"  sweep {time.time()-t1:.1f}s", flush=True)

    return codes.astype(np.uint8), s_full, b_full


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hesseans", default="./hesseans-128x512")
    ap.add_argument("--src", default="./Qwen3.8-27B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--only", default=None,
                    help="substring filter on keys (debug)")

    args = ap.parse_args(argv)
    bits_by_hf, imp_by_hf, counts_by_hf = build_maps(gguf_path=args.gguf)
    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hes_dir = Path(args.hesseans)

    shard_names = sorted(p.name for p in src_dir.glob("model-*.safetensors"))
    print(f"{len(shard_names)} shards", flush=True)

    n_q_total = 0
    for sn in shard_names:
        dst = out_dir / sn
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip {sn}", flush=True)
            continue
        t_shard = time.time()
        d = mx.load(str(src_dir / sn))
        newd = {}
        for key, arr in d.items():
            if args.only and args.only not in key:
                continue
            newk, hf = transform_key(key)
            if hf is None or hf not in bits_by_hf or arr.ndim != 2:
                if not args.only:
                    newd[newk] = arr
                continue
            bits = bits_by_hf[hf]
            W = np.asarray(arr.astype(mx.float32), dtype=np.float32)
            O, I = W.shape
            iwf = hf + ".weight"
            if iwf in imp_by_hf:
                c = imp_by_hf[iwf] / counts_by_hf[iwf]
            else:
                c = np.full(I, 1.0 / I)
            fname = "H__" + hf.removesuffix(".weight").replace(".", "__") + ".npy"
            if not (hes_dir / fname).exists():
                # RTN fallback: same group-affine search, no feedback
                print(f"  NOTE {key}: no Hessian -> RTN", flush=True)
                Gg = I // GROUP_SIZE
                s_full = np.empty((O, Gg), dtype=np.float32)
                b_full = np.empty((O, Gg), dtype=np.float32)
                c2 = c.reshape(Gg, GROUP_SIZE).astype(np.float32)
                for r0 in range(0, O, 2048):
                    r1 = min(r0 + 2048, O)
                    s_r, b_r = choose_params(
                        W[r0:r1].reshape(r1 - r0, Gg, GROUP_SIZE), c2, bits)
                    s_full[r0:r1] = s_r
                    b_full[r0:r1] = b_r
                rep = np.repeat(np.arange(Gg), GROUP_SIZE)
                codes = np.clip(np.round(
                    (W - b_full[:, rep]) / s_full[:, rep]),
                    0, (1 << bits) - 1).astype(np.uint8)
                newd[newk] = pack_codes(codes, O, I, bits)
                prefix = newk[:-len(".weight")]
                newd[f"{prefix}.scales"] = mx.array(s_full).astype(mx.bfloat16)
                newd[f"{prefix}.biases"] = mx.array(b_full).astype(mx.bfloat16)
                n_q_total += 1
                del W
                mx.clear_cache()
                continue
            H = np.load(hes_dir / fname).astype(np.float32)
            assert H.shape == (I, I), (key, H.shape, W.shape)
            codes, s_full, b_full = gptq_direct(W, H, bits, args.damp, c)
            del H, W
            mx.clear_cache()
            newd[newk] = pack_codes(codes, O, I, bits)
            prefix = newk[:-len(".weight")]
            newd[f"{prefix}.scales"] = mx.array(s_full).astype(mx.bfloat16)
            newd[f"{prefix}.biases"] = mx.array(b_full).astype(mx.bfloat16)
            n_q_total += 1
        if not args.only:
            if not dst.parent.exists():
                print(f"WARN {dst.parent.name} missing -> recreating", flush=True)
                out_dir.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(dst), newd)
            print(f"wrote {sn}: {n_q_total} cumulative "
                  f"({time.time()-t_shard:.0f}s)", flush=True)
        del d, newd
    from direct_quantize import make_config
    make_config(Path(args.gguf), src_dir / "config.json",
                out_dir / "config.json")
    for name in ["generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "chat_template.jinja"]:
        template = Path("mlx-Qwen3.8-27B-UD-Q3_K_XL-imatrix") / name
        if template.exists():
            shutil.copy2(template, out_dir / name)


if __name__ == "__main__":
    main()
