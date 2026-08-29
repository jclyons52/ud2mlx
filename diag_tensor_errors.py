#!/usr/bin/env python3
"""Per-tensor weighted-error diff: unsloth GGUF vs our kq-direct build vs our
current-ggml re-encode (ours-enc GGUF). Memory-lean: streams one shard at a
time, holds only the current block's tensors.

Usage: ./.venv/bin/python diag_tensor_errors.py [--max-blocks N]
"""
import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src" / "ud2mlx"))
from dequant_gguf_to_hf import map_name  # noqa: E402

from mlx_kquant import dequantize as kq_dequantize  # noqa: E402
from mlx_kquant.codec_geometry import geometry  # noqa: E402
from mlx_kquant.imatrix import load_imatrix  # noqa: E402

BASE_DIR = ROOT / "Qwen3.8-27B"
GGUF_UN = ROOT / "Qwen3.8-27B-UD-Q2_K_XL.gguf"
GGUF_OURS = ROOT / "Qwen3.8-27B-Q2_K_XL-ours-enc.gguf"
KQ_DIR = ROOT / "mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct"
IMATRIX = ROOT / "imatrix_unsloth.gguf"

CODEC = {"IQ2_XXS": "iq2_xxs", "IQ2_XS": "iq2_xs", "IQ2_S": "iq2_s",
         "IQ3_XXS": "iq3_xxs", "IQ3_S": "iq3_s", "IQ1_S": "iq1_s",
         "IQ1_M": "iq1_m", "IQ4_XS": "iq4_xs", "IQ4_NL": "iq4_nl",
         "Q2_K": "q2_k", "Q3_K": "q3_k", "Q4_K": "q4_k", "Q5_K": "q5_k",
         "Q6_K": "q6_k", "Q8_0": "q8_0"}


def gguf_codec(t):
    name = t.tensor_type.name if hasattr(t.tensor_type, "name") else str(t.tensor_type)
    return CODEC.get(name)


def gguf_dequant(t, codec):
    """GGUF tensor -> float32, GGUF orientation (in, out) for 2D."""
    data = np.asarray(t.data).reshape(1, -1)
    shape = [int(d) for d in t.shape]  # [in, out]
    if len(shape) == 1:
        return np.asarray(kq_dequantize(mx.array(data, mx.uint8),
                                        mx.zeros((1,), mx.uint8), codec))
    n_in, n_out = shape[0], shape[1]
    flat = mx.array(data, mx.uint8)
    deq = kq_dequantize(flat, mx.zeros((1,), mx.uint8), codec)
    return np.asarray(deq).reshape(n_out, n_in)  # (out, in)


def head_perm_inv():
    out = np.empty(48, dtype=np.int64)
    for g in range(48):
        out[(g % 16) * 3 + g // 16] = g
    return out


def kq_key(hf_name):
    if hf_name == "lm_head.weight":
        return "language_model.lm_head"
    rest = hf_name.replace("model.language_model.", "")
    rest = rest.replace("model.layers.", "layers.")  # map_name emits model.layers.N
    if rest.endswith(".weight"):
        rest = rest[: -len(".weight")]
    return f"language_model.model.{rest}"


def build_base_index():
    """{hf_name: (shard_path, dtype)} without loading data."""
    idx = {}
    for sf in sorted(BASE_DIR.glob("model-*.safetensors")):
        with mx.mmap(str(sf)) if False else open(sf, "rb"):
            pass
    return idx


def base_lookup(hf_name):
    """Load one tensor from base shards (linear scan, memoized shard)."""
    global _cur_shard, _cur_d
    for sf in sorted(BASE_DIR.glob("model-*.safetensors")):
        if sf != _cur_shard:
            if _cur_d is not None:
                del _cur_d
            _cur_shard = sf
            _cur_d = mx.load(str(sf))
        if hf_name in _cur_d:
            t = _cur_d[hf_name]
            t = mx.astype(t, mx.float32)
            arr = np.asarray(t)
            return arr
    return None


_cur_shard = None
_cur_d = None


def werr(w, base, imp):
    d = w - base
    if imp is not None and imp.shape[0] == base.shape[1]:
        wts = imp[None, :]
        num = float((wts * d * d).sum())
        den = float((wts * base * base).sum())
    else:
        num = float((d * d).sum())
        den = float((base * base).sum())
    return (num / den) ** 0.5 if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-blocks", type=int, default=4)
    ap.add_argument("--out", default="diag_tensor_errors.json")
    args = ap.parse_args()

    im = load_imatrix(str(IMATRIX))
    im_hf = {}
    for gname, vec in im.items():
        h = map_name(gname)
        if h is not None:
            im_hf[h] = np.asarray(vec, dtype=np.float32)
    del im
    gc.collect()
    print(f"imatrix: {len(im_hf)} hf entries", flush=True)

    reader_un = GGUFReader(str(GGUF_UN))
    reader_our = GGUFReader(str(GGUF_OURS))
    tensors_un = {t.name: t for t in reader_un.tensors}
    tensors_our = {t.name: t for t in reader_our.tensors}

    cfg = json.loads((KQ_DIR / "config.json").read_text())
    per_tensor = cfg["quantization"]["per_tensor"]

    # which hf tensors we need, grouped by base shard
    wanted = []  # (gguf_name, hf, blk)
    for name in tensors_un:
        if not (name.startswith("blk.") and name.endswith(".weight")):
            continue
        blk = int(name.split(".")[1])
        if blk >= args.max_blocks:
            continue
        hf = map_name(name)
        if hf is None:
            hf = None
        if hf is not None:
            hf = hf.replace("model.layers.", "model.language_model.layers.", 1) \
                if not hf.startswith(("model.language_model.", "lm_head.", "model.embed_tokens")) else hf
            # token_embd / output from GGUF_PREFIX have different names; normalize
            if hf == "model.embed_tokens.weight":
                hf = "model.language_model.embed_tokens.weight"
        if hf is None:
            continue
        wanted.append((name, hf, blk))

    results = []
    shard_of = {}
    # find shard per hf name via safetensors headers (fast, no data load)
    import struct
    for sf in sorted(BASE_DIR.glob("model-*.safetensors")):
        with open(sf, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        for k in hdr:
            if k == "__metadata__":
                continue
            shard_of[k] = sf
    by_shard = defaultdict(list)
    for name, hf, blk in wanted:
        if hf in shard_of:
            by_shard[shard_of[hf]].append((name, hf, blk))

    for sf, items in sorted(by_shard.items()):
        d = mx.load(str(sf))
        for name, hf, blk in items:
            if hf not in d:
                continue
            w0 = np.asarray(mx.astype(d[hf], mx.float32))
            if w0.ndim != 2:
                continue  # conv1d (out,k,1) etc — skip for now
            n_out, n_in = w0.shape
            t = tensors_un[name]
            codec_un = gguf_codec(t)
            if codec_un is None:
                continue
            try:
                w_un = gguf_dequant(t, codec_un)
            except Exception as e:
                print(f"{name}: unsloth deq failed: {e}", flush=True)
                continue
            row = {"gguf": name, "codec_un": codec_un}
            row["err_unsloth"] = round(werr(w_un, w0, im_hf.get(hf)), 6)
            del w_un
            t_our = tensors_our.get(name)
            if t_our is not None:
                c_our = gguf_codec(t_our)
                row["codec_ours"] = c_our
                w_our = gguf_dequant(t_our, c_our)
                row["err_ours"] = round(werr(w_our, w0, im_hf.get(hf)), 6)
                del w_our
            key = kq_key(hf)
            codec_kq = per_tensor.get(key)
            del w0
            results.append(row)
            print(json.dumps(row), flush=True)
        del d
        gc.collect()

    (ROOT / args.out).write_text(json.dumps(results, indent=1))

    agg = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for r in results:
        a = agg[r["codec_un"]]
        for i, lbl in ((0, "unsloth"), (2, "ours")):
            v = r.get(f"err_{lbl}")
            if v is not None:
                a[i] += v
                a[i + 1] += 1
    print(f"\n{'codec':10} {'n':>4} {'unsloth':>9} {'ours':>9}")
    for c, a in sorted(agg.items()):
        u = a[0] / a[1] if a[1] else float("nan")
        o = a[2] / a[3] if a[3] else float("nan")
        print(f"{c:10} {a[1]:>4} {u:9.4f} {o:9.4f}")


def kq_tensors_lazy(sf, key):
    return set()


if __name__ == "__main__":
    main()
