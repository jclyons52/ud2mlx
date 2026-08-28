"""Validate numpy IQ dequant ports vs gguf-py, per format, on real tensors."""
import numpy as np
from gguf import GGUFReader

GGUF = '/Users/josephlyons/Projects/jclyons52/ud2mlx/Qwen3.8-27B-UD-Q2_K_XL.gguf'
BASE = '/Users/josephlyons/Projects/jclyons52/ud2mlx/'

# --- tables (extracted from ggml-common.h, dumped to npy by make_tables.py) ---
grids = {k: np.load(BASE + f'iq_{k}.npy') for k in
         ('iq2xxs', 'iq2xs', 'iq2s', 'iq3xxs', 'iq3s', 'iq1s', 'iq4xs', 'iq4nl4')}
ksigns = np.load(BASE + 'ksigns_iq2xs.npy')          # (128,) uint8
ksigns64 = np.load(BASE + 'ksigns64.npy')            # (128,) uint64
kmask_iq2xs = 1 << np.arange(8, dtype=np.uint8)

# block sizes per type: (scale_bytes, extra, qs_layout)
# all handled explicitly below per format


def dequant_iq2_xxs(raw):
    nb = raw.shape[0]
    d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(nb)
    qs = raw[:, 2:].reshape(nb, 8, 8)
    a32 = qs.view(np.uint32).reshape(nb, 8, 2)
    scale = d[:, None] * (0.5 + (a32[:, :, 1] >> 28).astype(np.float32)) * 0.25
    out = np.empty((nb, 256), dtype=np.float32)
    for l in range(4):
        g = grids['iq2xxs'][qs[:, :, l].astype(np.intp)].view(np.uint8).reshape(nb, 8, 8)
        s = ksigns[((a32[:, :, 1] >> np.uint32(7 * l)) & np.uint32(127)).astype(np.intp)]
        signs = np.where((s[:, :, None] & kmask_iq2xs[None, None, :]) != 0, -1.0, 1.0)
        out[:, l*32:(l+1)*32] = (scale * g.astype(np.float32) * signs).reshape(nb, 32)
    return out.reshape(-1)


if __name__ == '__main__':
    r = GGUFReader(GGUF)
    want = ['IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ3_XXS', 'IQ3_S', 'IQ1_S', 'IQ4_XS',
            'Q2_K', 'Q4_K', 'Q6_K']
    picks = {}
    for t in r.tensors:
        tn = t.tensor_type.name
        if tn in want and tn not in picks:
            picks[tn] = t
    for tn, t in picks.items():
        print(f"{tn:8s} {t.name:40s} n_bytes={t.n_bytes:>12,} shape={t.shape}")
