"""Unsloth Dynamic 2.0 per-tensor quant recipe for mlx_lm.convert.

Reference: https://github.com/ml-explore/mlx-lm/discussions/1062
"""
from typing import Union

# --- recipe knobs -----------------------------------------------------------
EMBED_BITS   = 5   # recipe: 5  (<1% of params, big quality impact)
LM_HEAD_BITS = 6   # recipe: 6  (cheapest quality insurance)
QKV_BITS     = 5   # recipe: 5  (KLD 1.5-2.9, AWQ-correctable)
DOWN_BITS    = 4   # recipe: 4  (slightly sensitive)
GATE_UP_BITS = 3   # recipe: 3  (robust to noise)
GROUP_SIZE   = 64  # must be >= 32 (16 unsupported); 64 = best decode speed


def unsloth_predicate(path: str, module) -> Union[bool, dict]:
    """Return quantization params for `path`, or False to keep bf16."""
    leaf = path.split(".")[-1]

    # Tiny byte share, outsized quality effect.
    if path.endswith("embed_tokens"):
        return {"bits": EMBED_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if path.endswith("lm_head"):
        return {"bits": LM_HEAD_BITS, "group_size": GROUP_SIZE, "mode": "affine"}

    if leaf in ("gate_proj", "up_proj"):
        return {"bits": GATE_UP_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if leaf == "down_proj":
        return {"bits": DOWN_BITS, "group_size": GROUP_SIZE, "mode": "affine"}
    if leaf in ("q_proj", "k_proj", "v_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
        return {"bits": QKV_BITS, "group_size": GROUP_SIZE, "mode": "affine"}

    # Highest KLD; no preceding norm, AWQ can't help. Keep full precision.
    if leaf in ("o_proj", "out_proj"):
        return False

    # Everything else (norms, conv buffers, gates): untouched.
    return False
