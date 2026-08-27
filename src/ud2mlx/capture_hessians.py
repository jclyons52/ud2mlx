#!/usr/bin/env python3
"""Capture per-linear activation matrices from the fp16 model.

Runs calibration tokens through the model block-by-block using the
Catcher-module pattern (validated in the AWQ attempt). For each Linear it
accumulates H = A^T A / n (fp32, I x I) and saves one .npz per weight key.

Output layout: <outdir>/H__<key with dots replaced by __>.npz  (+ meta.json)

Memory notes: H for I=17408 is ~1.2 GB fp32; we accumulate on CPU in fp32.
Calibration: 16 sequences x 512 tokens is enough for a stable H estimate
(standard GPTQ uses 128x2048 or 32x512; 16x512 = 8192 samples of columns).
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map, tree_map_with_path

from mlx_lm.utils import load


def make_calib(tokenizer, n_seq, seq_len, seed=123):
    import json as _json

    texts = []
    with open("wikitext-2/train.jsonl") as f:
        for line in f:
            texts.append(_json.loads(line)["text"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))
    ids: list[int] = []
    need = n_seq * seq_len
    for i in order:
        if len(ids) >= need:
            break
        ids.extend(tokenizer.encode(texts[i]))
    return mx.array(ids[:need]).reshape(n_seq, seq_len)


class Catcher(nn.Module):
    """Wraps a Linear; records running A^T A for its inputs.

    IMPORTANT: mx.eval(H_inc) inside __call__ is load-bearing. Without it
    MLX accumulates a lazy graph across all blocks/weights and the process
    OOMs into swap (observed: 35 GB swap on this 32 GB machine).
    """

    def __init__(self, orig):
        super().__init__()
        self.orig_mod = orig

    def __call__(self, x, *a, **kw):
        # flatten leading dims -> (N, I)
        A = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        H_inc = mx.transpose(A) @ A  # (I, I)
        mx.eval(H_inc)  # materialize NOW or the graph explodes (mx.eval returns None!)
        if hasattr(self.orig_mod, "_H"):
            self.orig_mod._H = self.orig_mod._H + H_inc
        else:
            self.orig_mod._H = H_inc
        return self.orig_mod(x, *a, **kw)


def capture_block_activations(block, inputs, mask):
    """Run block once with Catchers installed; returns outputs and {path: H}."""
    orig_leaves = block.leaf_modules()

    captured = tree_map(
        lambda m: Catcher(m) if isinstance(m, nn.Linear) else m,
        orig_leaves,
        is_leaf=nn.Module.is_module,
    )
    block.update_modules(captured)
    outputs = block(inputs, mask=mask)
    block.update_modules(orig_leaves)

    Hs = {}

    def collect(path, mod):
        # after swap-back the leaves are the ORIGINAL Linears carrying _H;
        # checking isinstance(mod, Catcher) here always fails.
        if hasattr(mod, "_H"):
            Hs[path] = mod.orig_mod._H if hasattr(mod, "orig_mod") else mod._H
            delattr(mod, "_H")

    tree_map_with_path(collect, orig_leaves, is_leaf=nn.Module.is_module)
    return outputs, Hs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./Qwen3.8-27B")
    ap.add_argument("--out", default="./hesseans")
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok, config = load(args.src, return_config=True)
    calib = make_calib(tok, args.n_seq, args.seq_len, args.seed)

    from mlx_lm.models.qwen3_5 import create_ssm_mask
    from mlx_lm.models.base import create_attention_mask

    fa_mask = create_attention_mask(calib)
    ssm_mask = create_ssm_mask(calib)

    lm = model.language_model.model

    # embed first (quantize-free: just compute inputs)
    inputs = lm.embed_tokens(calib)
    mx.eval(inputs)
    print(f"inputs: {inputs.shape}")

    layers = lm.layers
    meta = {"weights": {}}

    for li in range(len(layers)):
        prefix = f"model.layers.{li}"
        block = layers[li]
        blk_mask = ssm_mask if getattr(block, "is_linear", False) else fa_mask
        _, Hs = capture_block_activations(block, inputs, blk_mask)
        inputs = block(inputs, mask=blk_mask)
        mx.eval(inputs)

        for path, H in Hs.items():
            key = f"{prefix}.{path}"
            H_np = np.asarray(H, dtype=np.float32)
            n = calib.shape[0] * calib.shape[1]
            H_np = (H_np / n).astype(np.float32)
            fname = "H__" + key.replace(".", "__") + ".npy"
            # raw .npy, NO compression: zlib on ~100MB float arrays was the
            # other reason the first run crawled (500 files x minutes each)
            np.save(out_dir / fname, H_np)
            meta["weights"][key] = fname
        print(f"L{li}: saved {len(Hs)} Hessians", flush=True)
        mx.clear_cache()

    meta["n_seq"] = args.n_seq
    meta["seq_len"] = args.seq_len
    meta["seed"] = args.seed
    json.dump(meta, open(out_dir / "meta.json", "w"))
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
