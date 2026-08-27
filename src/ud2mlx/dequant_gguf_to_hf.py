#!/usr/bin/env python3
"""Dequantize an unsloth-dynamic GGUF (qwen35 arch) into HF-layout bf16 safetensors
that mlx_lm can load and re-quantize.

Key facts (verified against mlx_lm 0.31.3 source and the GGUF header):
- gguf.quants.dequantize returns HF orientation (out, in) for every quant type
  in this file (Q3_K, IQ2/3/4_*, Q2_K, Q4/5/6_K, Q8_0, F32).
- GGUF linear weights are stored (in, out); dequantize already yields (out, in).
- mlx_lm Model.sanitize prefixes keys with "language_model.". The MTP block
  (blk.64.*, nextn.*) is stripped by mlx_lm 0.31.3's qwen3_5 sanitizer, so it is
  dropped here.
- GGUF norms are verified ABSOLUTE (max up to 2.7), so conv1d is written
  directly in mlx layout (out, kernel, in/groups); writing the torch layout
  would trip sanitize's `has_unsanitized_conv1d` branch and wrongly add 1.0 to
  every norm.
- A_log and dt_bias are kept fp32 (mlx cast_predicate excludes A_log).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

# ---------------------------------------------------------------------------
# Config (flat; mlx_lm qwen3_5 ModelArgs wraps it into text_config).
# Values verified against the official mlx-community/Qwen3.8-27B-MTP-4bit
# config and the GGUF metadata (qwen35.*).
# ---------------------------------------------------------------------------
CONFIG = {
    "model_type": "qwen3_5",
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "rms_norm_eps": 1e-06,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "linear_num_value_heads": 48,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "full_attention_interval": 4,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
    },
    "dtype": "bfloat16",
}

GGUF_PREFIX = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",  # lm_head sits directly under language_model
    "output_norm.weight": "model.norm.weight",
}

FFN_PROJ = {
    "ffn_gate.weight": "gate_proj",
    "ffn_up.weight": "up_proj",
    "ffn_down.weight": "down_proj",
}

LEAF_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
}

NUM_LAYERS = 64  # blk.64 is the MTP block -> dropped


def map_name(gguf_name: str):
    if gguf_name in GGUF_PREFIX:
        return GGUF_PREFIX[gguf_name]
    m = re.match(r"blk\.(\d+)\.(.+)", gguf_name)
    if not m:
        return None
    i, rest = int(m.group(1)), m.group(2)
    if i >= NUM_LAYERS:
        return None  # MTP block
    if rest in FFN_PROJ:
        return f"model.layers.{i}.mlp.{FFN_PROJ[rest]}.weight"
    if rest in LEAF_MAP:
        return f"model.layers.{i}.{LEAF_MAP[rest]}"
    return None


def plan_shards(tensors, target_bytes):
    """Greedy pack (name, bytes) into shards of ~target_bytes."""
    shards, cur, cur_size = [], [], 0
    for item in tensors:
        size = item[2]
        if cur and cur_size + size > target_bytes:
            shards.append(cur)
            cur, cur_size = [], 0
        cur.append(item)
        cur_size += size
    if cur:
        shards.append(cur)
    return shards


def dequantize_gguf(gguf: str, out: Path, target_shard_bytes: int = 2 * 2**30):
    """Dequantize a qwen35-arch GGUF into bf16 HF-layout safetensors + config,
    then strictly validate with mlx_lm. Raises SystemExit on mismatch."""
    reader = GGUFReader(gguf, "r")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] reading metadata: {len(reader.tensors)} tensors")

    # Pass 1: map names, plan shard sizes (metadata only).
    planned = []  # (hf_name, gguf_tensor, nbytes, out_shape)
    for t in reader.tensors:
        hf = map_name(t.name)
        if hf is None:
            continue
        shape = tuple(int(x) for x in t.shape)
        if hf.endswith("conv1d.weight"):
            out_shape = (shape[1], shape[0], 1)  # (out, kernel, in/groups)
            n = shape[1] * shape[0] * 2
        elif hf.endswith(("A_log", "dt_bias")):
            out_shape = shape[::-1]
            n = int(np.prod(shape)) * 4
        else:
            out_shape = shape[::-1]
            n = int(np.prod(shape)) * 2
        planned.append((hf, t, n, out_shape))
    skipped = [t.name for t in reader.tensors if map_name(t.name) is None]
    print(f"    mapped {len(planned)} tensors; skipped {len(skipped)} (MTP/nextn)")

    shards = plan_shards(planned, target_shard_bytes)
    print(
        f"[2/4] writing {len(shards)} shards "
        f"(total ~{sum(n for _, _, n, _ in planned) / 2**30:.1f} GB)"
    )

    weight_map = {}
    written_shapes = {}
    # Pass 2: dequantize + write (streams one tensor at a time).
    for si, shard in enumerate(shards, 1):
        buf = {}
        for hf, t, _, out_shape in shard:
            arr = dequantize(np.asarray(t.data), t.tensor_type)  # (out, in) fp32
            if hf.endswith("conv1d.weight"):
                arr = arr.reshape(out_shape)
            if hf.endswith(("A_log", "dt_bias")):
                arr = mx.array(arr)  # keep fp32
            else:
                arr = mx.array(arr).astype(mx.bfloat16)
            assert arr.shape == out_shape, (hf, arr.shape, out_shape)
            buf[hf] = arr
            written_shapes[hf] = out_shape
        fname = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(out / fname, buf)
        for k in buf:
            weight_map[k] = fname
        del buf
        print(f"    wrote {fname}")

    json.dump(weight_map, open(out / "model.safetensors.index.json", "w"), indent=1)
    json.dump(CONFIG, open(out / "config.json", "w"), indent=1)
    print(f"[3/4] wrote config.json + model.safetensors.index.json -> {out}")

    # Validation: instantiate the mlx model and load with strict=True.
    print("[4/4] validating with mlx_lm.load_model (strict)...")
    import mlx.utils as mxu
    from mlx_lm.utils import load_model

    model, _ = load_model(out)
    params = dict(mxu.tree_flatten(model.parameters()))
    param_items = {k: tuple(v.shape) for k, v in params.items()}
    want = {("language_model." + k): v for k, v in written_shapes.items()}
    missing = set(param_items) - set(want)
    extra = set(want) - set(param_items)
    shape_bad = {
        k: (want[k], param_items[k])
        for k in want
        if k in param_items and want[k] != param_items[k]
    }
    print(f"    model params: {len(param_items)}, written weights: {len(want)}")
    if missing:
        print("    MISSING (model has, file lacks):", sorted(missing)[:8])
        sys.exit(1)
    if extra:
        print("    EXTRA (file has, model lacks):", sorted(extra)[:8])
        sys.exit(1)
    if shape_bad:
        print("    SHAPE MISMATCH:", {k: v for k, v in list(shape_bad.items())[:8]})
        sys.exit(1)
    print("    OK: exact key + shape match; model loaded with strict=True")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="path to the .gguf file")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--target-shard-bytes", type=int, default=2 * 2**30, help="~2 GB shards"
    )
    args = ap.parse_args(argv)
    dequantize_gguf(args.gguf, Path(args.out), args.target_shard_bytes)


if __name__ == "__main__":
    main()
