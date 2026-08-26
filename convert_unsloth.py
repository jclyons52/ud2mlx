"""Run the unsloth-dynamic MLX conversion (custom predicate -> convert()).

Usage: python convert_unsloth.py [hf-path] [mlx-path]
       (defaults: Qwen/Qwen3.8-27B, mlx-qwen3.8-27b-unsloth)
"""
import sys

from mlx_lm.convert import convert
from unsloth_mlx_quant import unsloth_predicate

convert(
    hf_path=sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.8-27B",
    mlx_path=sys.argv[2] if len(sys.argv) > 2 else "mlx-qwen3.8-27b-unsloth",
    quantize=True,
    q_group_size=64,                     # fallback (never hit; predicate is exhaustive)
    q_bits=4,                            # fallback (never hit)
    quant_predicate=unsloth_predicate,
    dtype="bfloat16",                    # o_proj/out_proj stay bf16, per recipe
)
