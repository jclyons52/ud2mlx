#!/usr/bin/env python3
"""Dequant the kq-direct MLX checkpoint back to bf16 HF safetensors for
convert_hf_to_gguf.py + llama-perplexity. Isolates kq ENCODER quality from the
MLX runtime: if the resulting GGUF measures ~7.3 on llama-perplexity, the kq
encoders are fine and the gap lives in the MLX dequant/matmul path.

Output: kq-direct-deq/ (HF-format model dir, bf16 safetensors)
"""
import json
import shutil
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).parent

from mlx_kquant import dequantize as kq_dequantize  # noqa: E402

KQ_DIR = ROOT / "mlx-Qwen3.8-27B-UD-Q2_K_XL-kq-direct"
BASE = ROOT / "Qwen3.8-27B"
OUT_DIR = ROOT / "kq-direct-deq"


def hf_key(k):
    """mlx checkpoint key -> HF key (reverse of direct_kquant_q2.mlx_key)."""
    if k == "language_model.lm_head" or k == "language_model.lm_head.weight":
        return "lm_head.weight"
    rest = k
    if rest.startswith("language_model.model."):
        rest = rest[len("language_model.model."):]
    elif rest.startswith("language_model."):
        rest = rest[len("language_model."):]
    else:
        return k
    if rest.endswith(".weight"):
        rest = rest[: -len(".weight")]
    if rest.endswith(("A_log", "dt_bias")):
        return f"model.language_model.{rest}"  # these are bare (no .weight)
    return f"model.language_model.{rest}.weight"


NORM_KEY_EXACT = ("language_model.model.norm.weight",)


def to_hf(key, t):
    """Runtime kq-direct tensor -> HF-format tensor for `key`.

    The checkpoint stores what the MLX runtime wants, not what an HF checkpoint
    looks like, so two families have to be converted back:

    * RMS norms are absolute (base + 1) — verified: kq-direct input_layernorm
      mean 1.0325 vs base 0.0325. `linear_attn.norm` is the exception (written
      raw). convert_hf_to_gguf adds that same +1 when it reads an HF dir, so
      passing the runtime value through yields base + 2.
    * conv1d matches the runtime layout (out, kernel, 1); torch/HF is
      (out, 1, kernel), which is what the converter's squeeze(1) expects.
    """
    if key.endswith("linear_attn.conv1d.weight"):
        return mx.transpose(t, (0, 2, 1))
    is_norm = (key in NORM_KEY_EXACT
               or key.endswith(("layernorm.weight", "q_norm.weight",
                                "k_norm.weight")))
    if is_norm:
        return mx.astype(mx.astype(t, mx.float32) - 1.0, t.dtype)
    return t


def dequant_shard(sf, per_tensor):
    out = {}
    d = mx.load(str(sf))
    for k, t in d.items():
        if k.endswith(".scales"):
            continue
        bare = k[:-len(".weight")] if k.endswith(".weight") else k
        if bare not in per_tensor:
            out[hf_key(k)] = to_hf(k, t)  # aux tensors: runtime -> HF layout
            continue
        codec = per_tensor[bare]
        n_out = t.shape[0]
        wq = kq_dequantize(t.reshape(1, -1), mx.zeros((1,), mx.uint8), codec)
        w = mx.reshape(wq, (n_out, -1))
        out[hf_key(k)] = mx.astype(w, mx.bfloat16)
    return out


def main():
    cfg = json.loads((KQ_DIR / "config.json").read_text())
    per_tensor = cfg["quantization"]["per_tensor"]
    out_dir = OUT_DIR
    out_dir.mkdir(exist_ok=True)
    shards = sorted(KQ_DIR.glob("model-*.safetensors"))
    n = len(shards)
    for i, sf in enumerate(shards, 1):
        sd = dequant_shard(sf, per_tensor)
        mx.save_safetensors(str(out_dir / f"model-{i:05d}-of-{n:05d}.safetensors"), sd)
        print(f"shard {i}/{n} done", flush=True)
    for aux in ("config.json", "generation_config.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja",
                "special_tokens_map.json"):
        src = KQ_DIR / aux
        if src.exists():
            shutil.copy(src, out_dir / aux)
    c = json.loads((out_dir / "config.json").read_text())
    c.pop("quantization", None)
    (out_dir / "config.json").write_text(json.dumps(c, indent=2))
    print("done:", out_dir)


if __name__ == "__main__":
    main()
