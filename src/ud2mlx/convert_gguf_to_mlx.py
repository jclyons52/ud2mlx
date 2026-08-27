#!/usr/bin/env python3
"""One-shot: convert any Qwen3.8-27B (qwen35-arch) GGUF quant to MLX.

Reproduces the pipeline from unsloth-mlx-quant.md for a GGUF of your choice
(e.g. Qwen3.8-27B-UD-Q4_K_M.gguf, any quant type):

    GGUF -> verify arch/config -> dequantize to bf16 (dequant_gguf_to_hf.py)
        -> strict load validation -> mlx_lm.convert with a quant recipe
        -> summary

Usage:
  python convert_gguf_to_mlx.py --gguf /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf
        [--out DIR]            # dequantized bf16 intermediate (default: <stem>-deq)
        [--mlx-out DIR]        # final MLX model (default: mlx-<stem>)
        [--deq-dir DIR]        # reuse an existing dequantized dir (skip dequant)
        [--hf-path DIR]        # convert from an HF/fp16 dir instead (no dequant;
                               #   e.g. ./Qwen3.8-27B for v3.0 allocation on clean
                               #   weights). Predicate still comes from --gguf.
        [--tokenizer-from DIR] # dir with tokenizer files (default: ./Qwen3.8-27B)
        [--recipe]             # (default) published Unsloth Dynamic 2.0 table:
                               #   3-bit gate/up, 4-bit down, 5-bit qkv/in_proj,
                               #   5-bit embed, 6-bit lm_head, bf16 o/out_proj
        [--match-source-quants]# instead: keep each tensor at the bit-width of
                               #   the GGUF's own quant type (Q2/IQ2* -> 2,
                               #   Q3/IQ3* -> 3, Q4/IQ4* -> 4, Q5* -> 5, Q6* -> 6,
                               #   Q8_0 -> 8, F16/F32 -> bf16). Reproduces the
                               #   source GGUF's dynamic allocation (e.g. the
                               #   v3.0 Q3_K_XL mix) in MLX.

  v3.0 allocation on clean fp16 weights (best of both):
    python convert_gguf_to_mlx.py --gguf ...Q3_K_XL.gguf \
      --match-source-quants --hf-path ./Qwen3.8-27B

Scope: this arch mapping (qwen35) covers Qwen3.8-27B / Qwen3.5-27B-family
checkpoints. Other architectures require extending `map_name` in
dequant_gguf_to_hf.py; the script refuses to run on a different arch.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from .dequant_gguf_to_hf import CONFIG, map_name, dequantize_gguf
from .unsloth_mlx_quant import unsloth_predicate

# GGUF quant type -> MLX affine bits (used by --match-source-quants).
# F16/F32/BF16 tensors are kept bf16 (predicate returns False).
GGUF_TYPE_BITS = {
    "Q2_K": 2, "IQ2_XXS": 2, "IQ2_XS": 2, "IQ2_S": 2,
    "Q3_K": 3, "IQ3_XXS": 3, "IQ3_S": 3,
    "Q4_0": 4, "Q4_1": 4, "Q4_K": 4, "IQ4_NL": 4, "IQ4_XS": 4,
    "Q5_0": 5, "Q5_1": 5, "Q5_K": 5,
    "Q6_K": 6,
    "Q8_0": 8, "Q8_1": 8,
}

TOKENIZER_FILES = [
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "generation_config.json",
    "chat_template.jinja",
]

# qwen35 metadata keys cross-checked against CONFIG (same checkpoint family).
ARCH_CHECKS = [
    ("general.architecture", str, lambda v: v == "qwen35"),
    ("qwen35.embedding_length", int, lambda v: v == CONFIG["hidden_size"]),
    ("qwen35.feed_forward_length", int, lambda v: v == CONFIG["intermediate_size"]),
    ("qwen35.attention.head_count", int, lambda v: v == CONFIG["num_attention_heads"]),
    ("qwen35.attention.head_count_kv", int, lambda v: v == CONFIG["num_key_value_heads"]),
    ("qwen35.block_count", int, lambda v: v in (64, 65)),  # 65 = +MTP block
    ("qwen35.context_length", int, lambda v: v == CONFIG["max_position_embeddings"]),
    ("qwen35.attention.layer_norm_rms_epsilon", float, lambda v: abs(v - CONFIG["rms_norm_eps"]) < 1e-9),
    ("qwen35.ssm.state_size", int, lambda v: v == CONFIG["linear_value_head_dim"]),
    ("qwen35.ssm.inner_size", int, lambda v: v == CONFIG["linear_value_head_dim"] * CONFIG["linear_num_value_heads"]),
    ("qwen35.ssm.group_count", int, lambda v: v == CONFIG["linear_num_key_heads"]),
    ("qwen35.ssm.conv_kernel", int, lambda v: v == CONFIG["linear_conv_kernel_dim"]),
    ("qwen35.ssm.time_step_rank", int, lambda v: v == CONFIG["linear_num_value_heads"]),
]


def check_gguf(reader):
    """Assert the GGUF is a Qwen3.8-27B-family (qwen35) checkpoint."""
    problems = []
    for key, typ, ok in ARCH_CHECKS:
        f = reader.fields.get(key)
        if f is None:
            problems.append(f"{key}: missing")
            continue
        try:
            v = f.contents()
            if not ok(v):
                problems.append(f"{key}: {v!r}")
        except Exception as e:
            problems.append(f"{key}: unreadable ({e})")
    vocab = None
    for t in reader.tensors:
        if t.name == "token_embd.weight":
            vocab = int(t.shape[1])  # reader shape is (hidden, vocab)
            break
    if vocab != CONFIG["vocab_size"]:
        problems.append(f"vocab_size: {vocab} != {CONFIG['vocab_size']}")
    if problems:
        print("GGUF does not match the qwen35/Qwen3.8-27B config:")
        for p in problems:
            print(f"  - {p}")
        print("If this is a different architecture, extend `map_name` and "
              "`CONFIG` in dequant_gguf_to_hf.py first.")
        sys.exit(1)
    print(f"OK: qwen35 arch, vocab {vocab}, {len(reader.tensors)} tensors")


def copy_tokenizer(src: Path, dst: Path):
    if not src.is_dir():
        print(f"--tokenizer-from {src} not found; skipping tokenizer copy "
              f"(provide one, e.g. the fp16 download dir)")
        return
    for name in TOKENIZER_FILES:
        s = src / name
        if s.exists() and not (dst / name).exists():
            shutil.copy2(s, dst / name)
    present = [n for n in TOKENIZER_FILES if (dst / n).exists()]
    print(f"tokenizer files: {len(present)} ({', '.join(present[:3])}{'...' if len(present) > 3 else ''})")


def build_source_predicate(reader):
    """Per-tensor bits from the GGUF's own quant types (dynamic allocation)."""
    bits_map = {}
    for t in reader.tensors:
        hf = map_name(t.name)
        if hf is None:
            continue
        b = GGUF_TYPE_BITS.get(t.tensor_type.name)
        if b is None:
            continue  # F16/F32/BF16 -> bf16 (False)
        module_path = hf[:-len(".weight")] if hf.endswith(".weight") else hf
        bits_map["language_model." + module_path] = b
    print(f"source-quant bits mapped for {len(bits_map)} modules")

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        b = bits_map.get(path)
        if b is None:
            return False
        return {"bits": b, "group_size": 64, "mode": "affine"}

    return predicate


def validate_dir(out: Path):
    """Strict load + key-set check on an existing dequantized dir."""
    from mlx_lm.utils import load_model
    import mlx.utils as mxu

    model, _ = load_model(out)
    params = dict(mxu.tree_flatten(model.parameters()))
    idx = json.load(open(out / "model.safetensors.index.json"))
    want = {"language_model." + k for k in idx}
    have = set(params)
    missing = have - want
    extra = want - have
    print(f"validate: {len(have)} params vs {len(want)} weights")
    if missing or extra:
        print("  MISSING:", sorted(missing)[:5])
        print("  EXTRA:", sorted(extra)[:5])
        sys.exit(1)
    print("  OK: exact key match; model loaded with strict=True")


def summarize(mlx_out: Path):
    cfg = json.load(open(mlx_out / "config.json"))
    q = cfg.get("quantization", {})
    per = {k: v for k, v in q.items() if isinstance(v, dict)}
    from collections import Counter
    dist = Counter(v["bits"] for v in per.values())
    size = sum(p.stat().st_size for p in mlx_out.glob("*.safetensors")) / 2**30
    n = sum(dist.values())
    bpw = sum(b * c for b, c in dist.items()) / n if n else 0
    print(f"\nDone: {mlx_out}  ({size:.1f} GB, {bpw:.2f} avg bits on {n} quantized tensors)")
    print(f"Bit distribution: {dict(sorted(dist.items()))}")
    print("Load in oMLX by adding the local folder.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", default=None, help="dequantized bf16 dir (default <stem>-deq)")
    ap.add_argument("--mlx-out", default=None, help="final MLX dir (default mlx-<stem>)")
    ap.add_argument("--deq-dir", default=None, help="reuse existing dequantized dir")
    ap.add_argument("--hf-path", default=None,
                    help="convert from an HF/fp16 dir (skip dequant+tokenizer)")
    ap.add_argument("--tokenizer-from", default="Qwen3.8-27B")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--recipe", action="store_true", help="Unsloth Dynamic 2.0 table (default)")
    mode.add_argument("--match-source-quants", action="store_true",
                      help="per-tensor bits from the GGUF's own quant types")
    args = ap.parse_args(argv)

    from gguf import GGUFReader
    gguf_path = Path(args.gguf)
    stem = gguf_path.stem
    out = Path(args.out) if args.out else Path(stem + "-deq")
    mlx_out = Path(args.mlx_out) if args.mlx_out else Path("mlx-" + stem)

    if mlx_out.exists():
        print(f"refusing: {mlx_out} already exists (mlx_lm.convert requires an empty path)")
        sys.exit(1)

    reader = GGUFReader(gguf_path, "r")
    print(f"[1/6] {gguf_path.name}: {len(reader.tensors)} tensors")
    check_gguf(reader)

    if args.hf_path:
        out = Path(args.hf_path)
        print(f"[2/6] using HF/fp16 input dir {out} (no dequant; tokenizer from there)")
    elif args.deq_dir:
        out = Path(args.deq_dir)
        print(f"[2/6] reusing dequantized dir {out}")
        print(f"[3/6] tokenizer")
        copy_tokenizer(Path(args.tokenizer_from), out)
    else:
        print(f"[2/6] dequantizing -> {out}")
        dequantize_gguf(str(gguf_path), out)
        validate_dir(out)
        print(f"[3/6] tokenizer")
        copy_tokenizer(Path(args.tokenizer_from), out)

    predicate = build_source_predicate(reader) if args.match_source_quants else unsloth_predicate
    mode_name = "source-quants" if args.match_source_quants else "unsloth 2.0 recipe"
    print(f"[4/6] recipe: {mode_name}")

    print(f"[5/6] mlx_lm.convert -> {mlx_out}")
    from mlx_lm.convert import convert
    convert(
        hf_path=str(out),
        mlx_path=str(mlx_out),
        quantize=True,
        q_group_size=64,
        q_bits=4,
        quant_predicate=predicate,
        dtype="bfloat16",
    )

    print(f"[6/6] summary")
    summarize(mlx_out)


if __name__ == "__main__":
    main()
