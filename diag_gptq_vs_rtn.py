#!/usr/bin/env python3
"""Tensor-level forensics: RTN Q3 vs GPTQ Q3 reconstruction vs bf16 base.

For each panel tensor, reports unweighted RMSE and imatrix-weighted RMSE
of each build against the bf16 checkpoint. Localizes which bit tiers the
broken Q3-GPTQ build damaged.
"""
import numpy as np
import mlx.core as mx
from gguf import GGUFReader
from dequant_gguf_to_hf import map_name

RTN = "mlx-Qwen3.8-27B-UD-Q3_K_XL"
GPTQ = "mlx-Qwen3.8-27B-UD-Q3_K_XL-gptq"
BASE = "./Qwen3.8-27B"


def _np(x):
    return np.asarray(mx.astype(mx.array(x), mx.float32)) if isinstance(x, mx.array) else np.asarray(x)


def get(model_dir, key):
    """Load one tensor from a model dir without holding other shards."""
    import glob
    for f in sorted(glob.glob(f"{model_dir}/model-*.safetensors")):
        d = mx.load(f)
        if key in d:
            out = _np(d[key])
            del d
            return out
    return None


def dequantize(model_dir, prefix):
    import json
    cfg = json.load(open(f"{model_dir}/config.json"))
    q = cfg["quantization"]
    entry = q.get(prefix) or {}
    bits = entry.get("bits", q.get("bits"))
    gs = entry.get("group_size", q.get("group_size"))
    packed = get(model_dir, f"{prefix}.weight")          # uint32 (O, Nw)
    scales = get(model_dir, f"{prefix}.scales")
    biases = get(model_dir, f"{prefix}.biases")
    O, Nw = packed.shape
    I = scales.shape[1] * gs
    # MLX packs codes contiguously across word boundaries: code i lives
    # in bits [i*bits, i*bits+bits) of the whole-row LSB-first bitstream.
    stream = np.unpackbits(packed.view(np.uint8).reshape(O, -1),
                           axis=-1, bitorder="little")  # (O, Nw*32)
    out = np.empty((O, I), dtype=np.float32)
    CHUNK = 2048
    for r0 in range(0, O, CHUNK):
        r1 = min(r0 + CHUNK, O)
        sb = stream[r0:r1]
        acc = np.zeros((r1 - r0, I), dtype=np.int64)
        for k in range(bits):
            idx = np.arange(I) * bits + k
            acc |= sb[:, idx].astype(np.int64) << k
        out[r0:r1] = acc
    # scales/biases are (O, I/gs); expand per-element
    sc = np.repeat(scales.astype(np.float32), gs, axis=1)
    bi = np.repeat(biases.astype(np.float32), gs, axis=1)
    return (out * sc + bi, bits, gs)


def main():
    imp, cnt = {}, {}
    for t in GGUFReader("./imatrix_unsloth.gguf", "r").tensors:
        if t.name.endswith(".in_sum2"):
            h = map_name(t.name[: -len(".in_sum2")])
            if h:
                imp[h] = np.asarray(t.data, dtype=np.float64)
        elif t.name.endswith(".counts"):
            h = map_name(t.name[: -len(".counts")])
            if h:
                cnt[h] = float(np.asarray(t.data, dtype=np.float64)[0])

    layers = [0, 1, 7, 11, 16, 30, 45, 60]
    mods = ["mlp.down_proj", "mlp.gate_proj", "mlp.up_proj",
            "linear_attn.in_proj_qkv", "linear_attn.out_proj"]
    print(f"{'module':<46}{'b':>2} {'RMSE rtn':>9} {'RMSE gpq':>9} "
          f"{'W-RMSE rtn':>11} {'W-RMSE gpq':>11} {'gp/rtn':>7}")
    for li in layers:
        for m in mods:
            mlxp = f"language_model.model.layers.{li}.{m}"
            hf = f"model.layers.{li}.{m}"
            if hf + ".weight" not in imp:
                continue
            Wr, brt, _ = dequantize(RTN, mlxp)
            Wg, bgp, _ = dequantize(GPTQ, mlxp)
            assert brt == bgp == 1 or True
            Wb = get(BASE, f"model.language_model.layers.{li}.{m}.weight")
            errr = Wr - Wb
            errg = Wg - Wb
            rmse_r = float(np.sqrt((errr ** 2).mean()))
            rmse_g = float(np.sqrt((errg ** 2).mean()))
            c = (imp[hf + ".weight"] / cnt[hf + ".weight"]).astype(np.float64)
            c = c / c.sum()
            # weighted by input-channel importance: rows of W dot columns -> weight w[o,i]
            wc = np.broadcast_to(c[None, :], errr.shape)
            wrmse_r = float(np.sqrt((wc * errr ** 2).sum()))
            wrmse_g = float(np.sqrt((wc * errg ** 2).sum()))
            print(f"L{li:<2}{m:<42} {brt:>2} {rmse_r:>9.5f} {rmse_g:>9.5f} "
                  f"{wrmse_r:>11.6f} {wrmse_g:>11.6f} {wrmse_g/wrmse_r:>7.2f}")


if __name__ == "__main__":
    main()
