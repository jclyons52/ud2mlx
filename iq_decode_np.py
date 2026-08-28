"""Numpy ports of llama.cpp IQ dequantizers (QK_K=256), validated vs gguf-py.

Per super-block of 256 weights, 8 groups of 32. Group g occupies [g*32:(g+1)*32].
Within a group of 32, formats decode 4 sub-groups of 8 (l=0..3) at [l*8:(l+1)*8],
except IQ4_XS (2 sub-groups of 16) and IQ3_S/IQ3_XXS (2 sub-groups of 4+4).
"""
import numpy as np

BASE = '/Users/josephlyons/Projects/jclyons52/ud2mlx/'
G = {k: np.load(BASE + f'{k}.npy') for k in
     ('iq2xxs_grid', 'iq2xs_grid', 'iq2s_grid', 'iq3xxs_grid', 'iq3s_grid',
      'iq1s_grid', 'kvalues_iq4nl')}
KSIGNS = np.load(BASE + 'ksigns_iq2xs.npy')
KMASK = 1 << np.arange(8, dtype=np.uint8)
IQ1S_DELTA = 0.125

GB = {  # byte views of grid tables
    'iq2xxs': G['iq2xxs_grid'].view(np.uint8).reshape(256, 8),
    'iq2xs': G['iq2xs_grid'].view(np.uint8).reshape(512, 8),
    'iq2s': G['iq2s_grid'].view(np.uint8).reshape(1024, 8),
    'iq3xxs': G['iq3xxs_grid'].view(np.uint8).reshape(256, 4),
    'iq3s': G['iq3s_grid'].view(np.uint8).reshape(512, 4),
    'iq1s': G['iq1s_grid'].view(np.int8).reshape(2048, 8),
}

BLOCK_BYTES = {'IQ2_XXS': 66, 'IQ2_XS': 74, 'IQ2_S': 82, 'IQ3_XXS': 98,
               'IQ3_S': 110, 'IQ1_S': 50, 'IQ4_XS': 136}


def _signs(sbytes):
    """(nb, g, s) sign bytes over 8-bit masks -> float32 multipliers (nb, g, s, 8)."""
    return np.where((sbytes[..., None] & KMASK) != 0, -1.0, 1.0).astype(np.float32)


def _s16(raw):
    return raw[:, :2].copy().view(np.float16).astype(np.float32)  # (nb,1)


def dequant_iq2_xxs(raw):
    nb = raw.shape[0]
    g8 = raw[:, 2:66].reshape(nb, 8, 8)                          # per-group 8 bytes
    qs = g8[:, :, :4].astype(np.intp)                            # grid index bytes
    a32 = g8[:, :, 4:].copy().view(np.uint32).reshape(nb, 8)     # aux word (scale+signs)
    scale = _s16(raw).reshape(nb)[:, None] * (0.5 + (a32 >> np.uint32(28)).astype(np.float32)) * 0.25  # (nb,g)
    g = GB['iq2xxs'][qs]                                        # (nb,g,l,8)
    s = KSIGNS[((a32[:, :, None] >> np.uint32(7 * np.arange(4))) & 127).astype(np.intp)]
    out = (scale[:, :, None, None] * g.astype(np.float32) * _signs(s)).reshape(nb, 256)
    return out


def dequant_iq2_xs(raw):
    nb = raw.shape[0]
    qs = raw[:, 2:66].view(np.uint16).reshape(nb, 8, 4)         # (nb,g,l)
    sc = raw[:, 66:74]
    db = _s16(raw)[:, :, None] * (0.5 + np.stack([sc & 0xf, sc >> 4], axis=2).astype(np.float32)) * 0.25
    # db (nb,g,l,2): l//2 selects nibble; broadcast below via take
    g = GB['iq2xs'][(qs & 511).astype(np.intp)]                 # (nb,g,l,8)
    s = KSIGNS[((qs >> 9) & 127).astype(np.intp)]
    dl = np.take_along_axis(db, (np.arange(4) // 2)[None, None, :], axis=2)
    out = (dl[:, :, :, None] * g.astype(np.float32) * _signs(s)).reshape(nb, 256)
    return out


def dequant_iq2_s(raw):
    nb = raw.shape[0]
    qs = raw[:, 2:34].reshape(nb, 8, 4).astype(np.intp)         # low bytes
    sg_bytes = raw[:, 34:66].reshape(nb, 8, 4)                  # sign bytes
    qh = raw[:, 66:74].astype(np.uint32)                        # (nb,g)
    sc = raw[:, 66 + 8:66 + 16]
    db = _s16(raw)[:, :, None] * (0.5 + np.stack([sc & 0xf, sc >> 4], axis=2).astype(np.float32)) * 0.25
    shifts = np.uint32(8 - 2 * np.arange(4))
    hi = (qh[:, :, None] << shifts[None, None, :]) & np.uint32(0x300)   # (nb,g,l)
    g = GB['iq2s'][qs | hi.astype(np.intp)]                     # (nb,g,l,8)
    dl = np.take_along_axis(db, (np.arange(4) // 2)[None, None, :], axis=2)
    out = (dl[:, :, :, None] * g * _signs(sg_bytes)).reshape(nb, 256)
    return out


def dequant_iq3_xxs(raw):
    nb = raw.shape[0]
    qs = raw[:, 2:66].reshape(nb, 8, 8).astype(np.intp)         # (nb,g, 8 codes)
    a32 = raw[:, 66:98].view(np.uint32).reshape(nb, 8)          # (nb,g)
    scale = _s16(raw) * (0.5 + (a32 >> 28).astype(np.float32)) * 0.5
    s = KSIGNS[((a32[:, :, None] >> np.uint32(7 * np.arange(4))) & 127).astype(np.intp)]
    g1 = GB['iq3xxs'][qs[:, :, 0::2]]                           # (nb,g,4,4)
    g2 = GB['iq3xxs'][qs[:, :, 1::2]]
    sg = _signs(s)                                              # (nb,g,4,8)
    block = np.concatenate([g1 * sg[..., :4], g2 * sg[..., 4:]], axis=3).astype(np.float32)
    return (scale[:, :, None, None] * block).reshape(nb, 256)


def dequant_iq3_s(raw):
    nb = raw.shape[0]
    d = _s16(raw).reshape(nb)                                   # (nb,)
    q = raw[:, 2:66].reshape(nb, 8, 8).astype(np.intp)          # per-32w codes
    qh = raw[:, 66:74].reshape(nb, 4, 2).astype(np.uint32)      # per-64w
    signs = raw[:, 74:106].reshape(nb, 4, 8)
    sc = raw[:, 106:110]
    out = np.empty((nb, 256), dtype=np.float32)
    sh1 = np.uint32(8 - 2 * np.arange(4))
    sh2 = np.uint32(7 - 2 * np.arange(4))
    for ib in range(0, 8, 2):
        db1 = d * (1 + 2 * (sc[:, ib // 2] & 0xf).astype(np.float32))
        db2 = d * (1 + 2 * (sc[:, ib // 2] >> 4).astype(np.float32))
        for half, db in ((0, db1), (1, db2)):
            gbase = (ib + half) * 32
            qh0 = qh[:, ib // 2, half]
            sg8 = signs[:, ib // 2, 4 * half:4 * half + 4]      # (nb,4)
            sgn = _signs(sg8)                                   # (nb,4,8)
            for l in range(4):
                i1 = q[:, gbase // 32, 2 * l] | ((qh0 << sh1[l]) & 256).astype(np.intp)
                i2 = q[:, gbase // 32, 2 * l + 1] | ((qh0 << sh2[l]) & 256).astype(np.intp)
                g1, g2 = GB['iq3s'][i1].astype(np.float32), GB['iq3s'][i2].astype(np.float32)
                out[:, gbase + l * 8:gbase + l * 8 + 4] = db[:, None] * g1 * sgn[:, l, :4]
                out[:, gbase + l * 8 + 4:gbase + l * 8 + 8] = db[:, None] * g2 * sgn[:, l, 4:]
    return out.reshape(-1)


def dequant_iq1_s(raw):
    nb = raw.shape[0]
    qs = raw[:, 2:34].reshape(nb, 8, 4).astype(np.intp)
    qh = raw[:, 34:50].view(np.uint16).reshape(nb, 8)           # (nb,g)
    dl = _s16(raw) * (2 * ((qh >> 12) & 7).astype(np.float32) + 1)      # (nb,g)
    delta = np.where((qh & 0x8000) != 0, -IQ1S_DELTA, IQ1S_DELTA).astype(np.float32)
    idx = qs | (((qh[:, :, None] >> np.uint16(3 * np.arange(4))) & 7).astype(np.intp) << 8)
    g = GB['iq1s'][idx].astype(np.float32)                      # (nb,g,l,8)
    return (dl[:, :, None, None] * (g + delta[:, :, None, None])).reshape(nb, 256)


def dequant_iq4_xs(raw):
    nb = raw.shape[0]
    d = _s16(raw)
    sl = raw[:, 4:8].astype(np.uint32)                          # (nb,4) -> 8 nibbles
    sh = raw[:, 2:4].copy().view(np.uint16).reshape(nb).astype(np.uint32)  # (nb,)
    slw = np.repeat(sl, 2, axis=1)                              # (nb,8) per-ib low byte
    ls = (slw >> (4 * (np.arange(8) % 2))[None, :]) & 0xf
    ls = ls | (((sh[:, None] >> (2 * np.arange(8))) & 3) << 4)
    dl = d * (ls.astype(np.float32) - 32)                       # (nb,8)
    qs = raw[:, 8:136].reshape(nb, 8, 16)
    kv = G['kvalues_iq4nl'].astype(np.float32)
    out = np.concatenate([kv[qs & 0xf], kv[qs >> 4]], axis=2)   # (nb,8,32)
    return (out * dl[:, :, None]).reshape(nb, 256)


DEQUANT = {'IQ2_XXS': dequant_iq2_xxs, 'IQ2_XS': dequant_iq2_xs, 'IQ2_S': dequant_iq2_s,
           'IQ3_XXS': dequant_iq3_xxs, 'IQ3_S': dequant_iq3_s, 'IQ1_S': dequant_iq1_s,
           'IQ4_XS': dequant_iq4_xs}


if __name__ == '__main__':
    from gguf import GGUFReader, dequantize
    r = GGUFReader('/Users/josephlyons/Projects/jclyons52/ud2mlx/Qwen3.8-27B-UD-Q2_K_XL.gguf')
    picks = {}
    for t in r.tensors:
        tn = t.tensor_type.name
        if tn in DEQUANT and tn not in picks:
            picks[tn] = t
    ok = True
    for tn, t in picks.items():
        raw = np.frombuffer(t.data, dtype=np.uint8).reshape(-1, BLOCK_BYTES[tn])
        mine = DEQUANT[tn](raw).reshape(-1)
        gg = dequantize(t.data, t.tensor_type).astype(np.float32)
        diff = np.abs(mine - gg.reshape(-1)).max()
        ok &= diff == 0
        print(f"{'OK ' if diff == 0 else 'FAIL'} {tn:8s} {t.name:40s} max abs diff {diff:.3e}")
    print('ALL BIT-EXACT' if ok else 'MISMATCH')
