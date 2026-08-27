#!/usr/bin/env python3
"""Direct MLX quantizer: skips the bf16-grid -> mlx_lm.convert hop entirely.

Writes final MLX-format quantized weights (packed uint32 codes + scales +
biases) straight from the importance-weighted affine search. This removes
the converter's own RTN re-derivation, which destroyed ~29% relative RMSE
at 2-bit / ~16% at 3-bit during round-trip (measured, see RESUME-NOTES).

Key layout mirrors mlx_lm.convert output (text-only):
    model.language_model.*  ->  language_model.model.*
    lm_head.*               ->  language_model.lm_head.*
Visual-tower tensors are passed through unchanged from the bf16 base.
"""
import argparse
import glob
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

from .build_imatrix_quant import GROUP_SIZE, build_maps, weighted_quantize

SRC_DIR = Path("./Qwen3.8-27B")


def pack_codes(codes_u8, O, I, bits):
    """codes (O, I) uint8 values [0, qmax] -> packed uint32 (O, ceil(I*bits/32))."""
    bitmat = np.zeros((O, I * bits), dtype=np.uint8)
    for k in range(bits):
        bitmat[:, k::bits] = ((codes_u8 >> k) & 1)
    pad = (-bitmat.shape[1]) % 32
    if pad:
        bitmat = np.pad(bitmat, ((0, 0), (0, pad)))
    words = np.packbits(bitmat.reshape(O, -1), axis=-1, bitorder="little")
    return mx.array(words.view(np.uint32))


def transform_key(key):
    """Return (new_key, hf_map_name) following the mlx_lm convert renames."""
    if key.startswith("model.language_model."):
        rest = key[len("model.language_model."):]
        return f"language_model.model.{rest}", f"model.{rest}"
    if key == "lm_head.weight":
        return "language_model.lm_head.weight", "lm_head.weight"
    return key, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True,
                    help="bit-map source GGUF")
    ap.add_argument("--imatrix", default="./imatrix_unsloth.gguf")
    ap.add_argument("--src", default=str(SRC_DIR))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    src = Path(args.src)
    out = Path(args.out)

    import os
    os.environ.setdefault("IMATRIX_PATH", "")
    import build_imatrix_quant as biq
    # temporarily point module globals so build_maps sees our imatrix path
    old_imp = biq.IMATRIX_PATH
    biq.IMATRIX_PATH = args.imatrix
    try:
        bits_by_hf, imp_by_hf, counts_by_hf = biq.build_maps(args.gguf)
    finally:
        biq.IMATRIX_PATH = old_imp
    print(f"bits map: {len(bits_by_hf)} weights; imatrix: {len(imp_by_hf)} weights")

    out.mkdir(exist_ok=True)
    shards = sorted(src.glob("model-*.safetensors"))
    n_shards = len(shards)
    assert len(list(out.glob("model-*.safetensors"))) == 0, f"{out} not empty"

    n_quant = 0
    for idx, fn in enumerate(shards, 1):
        d = mx.load(str(fn))
        newd = {}
        for key, arr in d.items():
            newk, hf = transform_key(key)
            if hf is None or hf not in bits_by_hf or arr.ndim != 2:
                newd[newk] = arr
                continue
            bits = bits_by_hf[hf]
            O, I = arr.shape
            if hf in imp_by_hf:
                c = imp_by_hf[hf] / counts_by_hf[hf]
            else:
                print(f"  NOTE {key}: no imatrix entry -> uniform weighting")
                c = np.ones(I, dtype=np.float64) / I
            _, params = weighted_quantize(arr, bits, c, return_params=True)
            cs = [p[0] for p in params]
            ss = [p[1] for p in params]
            bs = [p[2] for p in params]
            codes_full = mx.concatenate(cs, axis=0).reshape(O, -1)  # (O, I)
            s_full = mx.concatenate(ss, axis=0)              # (O, G)
            b_full = mx.concatenate(bs, axis=0)              # (O, G)
            codes_np = np.asarray(codes_full).astype(np.uint8)
            packed = pack_codes(codes_np, O, I, bits)
            newd[newk] = packed
            newd[f"{hf_to_prefix(newk)}.scales"] = s_full
            newd[f"{hf_to_prefix(newk)}.biases"] = b_full
            n_quant += 1
            print(f"  {newk}: {bits}b {tuple((O, I))} -> direct")
        dest = out / fn.name
        mx.save_safetensors(str(dest), newd)
        del d, newd
        print(f"wrote {dest.name} ({idx}/{n_shards})")

    make_config(Path(args.gguf), src / "config.json", out / "config.json")
    for name in ["generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "chat_template.jinja"]:
        template = Path("mlx-Qwen3.8-27B-UD-Q3_K_XL-imatrix") / name
        if template.exists():
            shutil.copy2(template, out / name)
    print(f"quantized {n_quant} weights -> {out}")


def make_config(gguf_path, src_cfg, dst_cfg):
    """Build config.json with a quantization block matching the actual bits."""
    import json
    cfg = json.loads(src_cfg.read_text())
    # strips vision fields, mirroring text-only convert
    q = {"group_size": GROUP_SIZE, "bits": 4}
    _, bb, _ = None, None, None
    import os
    from dequant_gguf_to_hf import map_name
    from gguf import GGUFReader
    from convert_gguf_to_mlx import GGUF_TYPE_BITS
    reader = GGUFReader(str(gguf_path), "r")
    n = 0
    for t in reader.tensors:
        b = GGUF_TYPE_BITS.get(t.tensor_type.name)
        hf = map_name(t.name)
        if b is None or hf is None:
            continue
        if hf == "model.embed_tokens.weight":
            newk = "language_model.model.embed_tokens"
        elif hf == "lm_head.weight":
            newk = "language_model.lm_head"
        else:
            assert hf.startswith("model."), hf
            rest = hf[len("model."):]
            if rest.startswith("layers."):
                newk = f"language_model.model.{rest[:-len('.weight')]}"
            else:
                continue
        q[newk] = {"group_size": GROUP_SIZE, "bits": int(b),
                   "mode": "affine"}
        n += 1
    cfg["quantization"] = q
    dst_cfg.write_text(json.dumps(cfg, indent=2))
    print(f"config: {n} quantized-tensor overrides")
def hf_to_prefix(newk):
    return newk[:-len(".weight")]




if __name__ == "__main__":
    main()
