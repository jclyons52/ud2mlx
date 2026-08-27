"""Capture H = A^T A / n for a SELECTED set of weights (diag use; low disk)."""
import argparse, json
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_map, tree_map_with_path
from mlx_lm.utils import load
from capture_hessians import make_calib, capture_block_activations

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./Qwen3.8-27B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--keep", required=True, help="comma-sep hf keys (model.layers.N...)")
    args = ap.parse_args()
    keep = {k.strip() for k in args.keep.split(",")}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model, tok, _ = load(args.src, return_config=True)
    calib = make_calib(tok, args.n_seq, args.seq_len, args.seed)
    from mlx_lm.models.qwen3_5 import create_ssm_mask
    from mlx_lm.models.base import create_attention_mask
    fa_mask, ssm_mask = create_attention_mask(calib), create_ssm_mask(calib)
    lm = model.language_model.model
    inputs = lm.embed_tokens(calib); mx.eval(inputs)
    meta = {"weights": {}, "n_seq": args.n_seq, "seq_len": args.seq_len, "seed": args.seed}
    for li, block in enumerate(lm.layers):
        prefix = f"model.layers.{li}"
        blk_mask = ssm_mask if getattr(block, "is_linear", False) else fa_mask
        _, Hs = capture_block_activations(block, inputs, blk_mask)
        inputs = block(inputs, mask=blk_mask); mx.eval(inputs)
        for path, H in Hs.items():
            key = f"{prefix}.{path}"
            if key in keep:
                Hn = np.asarray(H, dtype=np.float32) / (args.n_seq * args.seq_len)
                fn = "H__" + key.replace(".", "__") + ".npy"
                np.save(out / fn, Hn.astype(np.float32))
                meta["weights"][key] = fn
        mx.clear_cache()
    json.dump(meta, open(out / "meta.json", "w"))
    print("saved", len(meta["weights"]), "Hessians ->", out)

if __name__ == "__main__":
    main()
