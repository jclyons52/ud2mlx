"""Convert an unsloth GGUF to a native kquant MLX checkpoint.

Raw-block passthrough: the GGUF wire bytes ARE the kquant packed rows, so
tensors are copied (zero-copy via load_gguf) without re-quantization.

WARNING — the output is NOT runnable as-is. GGUF stores the linear-attention
tensors in llama.cpp convention, and this script copies them verbatim:
  * `ssm_a` lands under `A_log` as A = -exp(A_log) in tiled V-head order, while
    the runtime applies exp(-exp(A_log)) and wants raw A_log in HF grouped order;
  * `dt_bias` and the conv1d v-channel segment stay in tiled head order;
  * the rows of `attn_qkv`, `attn_gate`, `ssm_alpha` (in_proj_a) and
    `ssm_beta` (in_proj_b), and the input columns of `ssm_out` (out_proj),
    are not unpermuted to HF grouped order.
A checkpoint built here and loaded directly evaluates at ~4x10^5 PPL — and the
passthrough path as a whole is dead: RESUME-NOTES.md records that even after
fix_passthrough_linear_attn.py the build still measured ~400k, so use
direct_kquant_q2.py (it quantizes the fp16 HF base directly and needs no
post-fix). fix_passthrough_linear_attn.py is kept for reference only and
hardcodes BUILD = ./mlx-Qwen3.8-27B-UD-Q2_K_XL-kq, so it patches that one
directory, not an arbitrary --out.
"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx_kquant as kq
from mlx_kquant.nn import bytes_per_row

sys.path.insert(0, str(Path(__file__).parent / 'src' / 'ud2mlx'))
from dequant_gguf_to_hf import map_name  # noqa: E402


def mlx_key(hf_name: str):
    """HF-layout key -> mlx_lm qwen35 module key (same rules as direct_quantize)."""
    if hf_name == 'model.embed_tokens.weight':
        return 'language_model.model.embed_tokens'
    if hf_name == 'lm_head.weight':
        return 'language_model.lm_head'
    if hf_name == 'model.norm.weight':
        return 'language_model.model.norm'
    assert hf_name.startswith('model.'), hf_name
    rest = hf_name[len('model.'):]
    if rest.startswith('layers.'):
        if rest.endswith('.weight'):
            rest = rest[:-len('.weight')]
        return f'language_model.model.{rest}'
    return None  # non-layer leaf we don't ship


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--src-config', required=True,
                    help='config.json of a proven text-only build (also donates aux files)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard-gb', type=float, default=2.0)
    args = ap.parse_args()
    print("""
!! NOT A RUNNABLE CHECKPOINT ON ITS OWN !!
GGUF linear-attention tensors are copied in llama.cpp convention:
  A_log   = -exp(A_log), tiled V-head order  (runtime wants raw log, grouped)
  dt_bias, conv1d v-channels               -> still tiled head order
  attn_qkv / attn_gate / ssm_alpha / ssm_beta rows and ssm_out in-cols
                                           -> not unpermuted
Use direct_kquant_q2.py instead (quantizes the HF base, no post-fix needed).
fix_passthrough_linear_attn.py only patches ./mlx-Qwen3.8-27B-UD-Q2_K_XL-kq
and that repaired build still measured ~4e5 PPL; the path is dead.
""", flush=True)
    arrays, codecs, meta, shapes = kq.load_gguf(args.gguf, zero_copy=True)
    print(f'[1/4] gguf: {len(arrays)} tensors, {len(codecs)} quantized')

    tensors = {}       # mlx key -> array
    per_tensor = {}    # mlx module key -> codec
    rows = []          # (key, nbytes) for sharding
    total = 0
    for name in sorted(arrays):
        hf = map_name(name)
        if hf is None:
            continue
        key = mlx_key(hf)
        if key is None:
            continue
        # A_log / dt_bias are plain array params: path has no '.weight' suffix
        bare = hf.endswith(("A_log", "dt_bias"))
        arr = arrays[name]
        codec = codecs.get(name)
        shape = shapes[name]           # gguf native, innermost-first
        if codec is not None:
            k_dim = shape[0]           # innermost = K
            n_out = shape[-1]
            bpr = bytes_per_row(codec, k_dim)
            n_rows = arr.nbytes // bpr
            assert arr.nbytes % bpr == 0 and n_rows == n_out, \
                f'{name}: {arr.nbytes}B vs {n_rows}x{bpr} (out={n_out})'
            tensors[key + '.weight'] = arr.reshape(n_rows, bpr)
            tensors[key + '.scales'] = mx.zeros((1,), mx.uint8)
            rows.append((key + '.scales', 1))
            per_tensor[key] = codec
        else:
            if hf.endswith('conv1d.weight'):
                # GGUF (kernel, out) -> mlx (out, kernel, 1); pre-sanitized so
                # qwen3_5.sanitize's unsanitized-conv1d branch never fires.
                arr = arr.astype(mx.bfloat16).reshape(shape[1], shape[0], 1)
            elif key is not None and hf.endswith(("A_log", "dt_bias")):
                arr = arr.astype(mx.float32).reshape(shape[::-1])
            else:
                arr = arr.astype(mx.bfloat16)
            tensors[key + ('' if bare else '.weight')] = arr
        total += arr.nbytes
        rows.append((key + ("" if bare else ".weight"), arr.nbytes))

    print(f'[2/4] mapped {len(tensors)} arrays, {total/1e9:.2f} GB, '
          f'{len(per_tensor)} kquant modules')

    cfg = json.loads(Path(args.src_config).read_text())
    cfg['quantization'] = {'mode': 'kquant', 'per_tensor': per_tensor}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    target = args.shard_gb * 2**30
    shards, cur, cur_bytes = [], [], 0
    for key, nb in rows:
        if cur and cur_bytes + nb > target:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(key)
        cur_bytes += nb
    if cur:
        shards.append(cur)

    print(f'[3/4] writing {len(shards)} shards')
    for i, keys in enumerate(shards, 1):
        d = {k: tensors[k] for k in keys}
        mx.save_safetensors(str(out / f'model-{i:05d}-of-{len(shards):05d}.safetensors'), d)

    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    for aux in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                'generation_config.json', 'special_tokens_map.json'):
        src = Path(args.src_config).parent / aux
        if src.exists():
            (out / aux).write_bytes(src.read_bytes())

    print(f'[4/4] done: {out}')


if __name__ == '__main__':
    main()
