"""Metal IQ dequant kernels via mx.fast.metal_kernel.

One shader per format. Source is the kernel BODY only — mlx generates the
signature from input dtypes (all inputs uint8, output fp16). tid maps to one
output element (one thread per 8 weights; 128 threads per superblock for
IQ4_XS which writes a lo/hi pair per byte-thread).
"""
import numpy as np
import mlx.core as mx

BASE = '/Users/josephlyons/Projects/jclyons52/ud2mlx/'
BLOCK_BYTES = {'IQ2_XXS': 66, 'IQ2_XS': 74, 'IQ2_S': 82, 'IQ3_XXS': 98,
               'IQ3_S': 110, 'IQ1_S': 50, 'IQ4_XS': 136}

U32 = lambda p: f"(uint)(({p})[0]) | ((uint)(({p})[1])<<8) | ((uint)(({p})[2])<<16) | ((uint)(({p})[3])<<24)"

BODY = {}

BODY['IQ2_XXS'] = f"""
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    device const uint8_t* q = b + 2 + 8*(off/32);
    uint l = (off % 32) / 8;
    uint a = {U32('q+4')};
    float db = d * 0.25f * (0.5f + (float)(a >> 28));
    device const uint8_t* gr = grid + (uint)q[l] * 8;
    uint8_t sb = aux[(a >> (7*l)) & 127];
    uint j = off % 8;
    out[tid] = (half)(db * (float)gr[j] * ((sb & (1<<j)) ? -1.0f : 1.0f));
"""

BODY['IQ2_XS'] = """
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = off / 32, l = (off % 32) / 8;
    device const uint8_t* w2 = b + 2 + 8*g + 2*l;
    uint w = (uint)w2[0] | ((uint)w2[1] << 8);
    // block_iq2_xs: 8 scale bytes at 66, one per group g; byte g's low nibble
    // holds l=0,1 and its high nibble l=2,3 (ggml dequantize_row_iq2_xs).
    uint nib = (l < 2) ? (b[66 + g] & 0xf) : (b[66 + g] >> 4);
    float db = d * 0.25f * (0.5f + (float)nib);
    device const uint8_t* gr = grid + (w & 511) * 8;
    uint8_t sb = aux[(w >> 9) & 127];
    uint j = off % 8;
    out[tid] = (half)(db * (float)gr[j] * ((sb & (1<<j)) ? -1.0f : 1.0f));
"""

BODY['IQ2_S'] = """
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = off / 32, l = (off % 32) / 8;
    // block_iq2_s: 8 scale bytes at 74, one per group g (not the IQ3_S layout,
    // which has 4 scale bytes shared by two groups); nibble selected by l.
    uint nib = (l < 2) ? (b[74 + g] & 0xf) : (b[74 + g] >> 4);
    float db = d * 0.25f * (0.5f + (float)nib);
    uint idx = (uint)b[2 + 4*g + l] | ((((uint)b[66 + g]) << (8 - 2*l)) & 0x300);
    device const uint8_t* gr = grid + idx * 8;
    uint8_t sb = b[34 + 4*g + l];
    uint j = off % 8;
    out[tid] = (half)(db * (float)gr[j] * ((sb & (1<<j)) ? -1.0f : 1.0f));
"""

BODY['IQ3_XXS'] = f"""
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = off / 32, l = (off % 32) / 8, j = off % 8;
    device const uint8_t* q = b + 2 + 8*g;
    uint a = {U32('b + 66 + 4*g')};
    float db = d * 0.5f * (0.5f + (float)(a >> 28));
    uint8_t sb = aux[(a >> (7*l)) & 127];
    if (j < 4) {{
        float v = (float)*(device const uint8_t*)(grid + (uint)q[2*l]*4 + j);
        out[tid] = (half)(db * v * ((sb & (1<<j)) ? -1.0f : 1.0f));
    }} else {{
        float v = (float)*(device const uint8_t*)(grid + (uint)q[2*l+1]*4 + (j-4));
        out[tid] = (half)(db * v * ((sb & (1<<j)) ? -1.0f : 1.0f));
    }}
"""

BODY['IQ3_S'] = """
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = off / 32, l = (off % 32) / 8, j = off % 8;
    uint halfi = g % 2;
    uint nib = (halfi == 0) ? (b[106 + g/2] & 0xf) : (b[106 + g/2] >> 4);
    float db = d * (1.0f + 2.0f * (float)nib);
    uint h = (uint)b[66 + (g/2)*2 + halfi];
    uint i1 = (uint)b[2 + 8*g + 2*l]   | ((h << (8 - 2*l)) & 256);
    uint i2 = (uint)b[2 + 8*g + 2*l+1] | ((h << (7 - 2*l)) & 256);
    uint8_t sb = b[74 + 8*(g/2) + 4*halfi + l];
    if (j < 4) {
        float v = (float)as_type<int8_t>(grid[i1*4 + j]);
        out[tid] = (half)(db * v * ((sb & (1<<j)) ? -1.0f : 1.0f));
    } else {
        float v = (float)as_type<int8_t>(grid[i2*4 + (j-4)]);
        out[tid] = (half)(db * v * ((sb & (1<<j)) ? -1.0f : 1.0f));
    }
"""

BODY['IQ1_S'] = """
    uint blk = tid / 256;
    uint off = tid % 256;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = off / 32, l = (off % 32) / 8, j = off % 8;
    uint h = (uint)b[34 + 2*g] | ((uint)b[35 + 2*g] << 8);
    float dl = d * (2.0f * (float)((h >> 12) & 7) + 1.0f);
    float delta = (h & 0x8000) ? -0.125f : 0.125f;
    uint idx = (uint)b[2 + 4*g + l] | (((h >> (3*l)) & 7) << 8);
    float gv = (float)as_type<int8_t>(grid[idx * 8 + j]);
    out[tid] = (half)(dl * (gv + delta));
"""

BODY['IQ4_XS'] = """
    uint blk = tid / 128;
    uint rem = tid % 128;
    device const uint8_t* b = data + blk * BB;
    float d = (float)as_type<half>((ushort)(b[0] | (b[1] << 8)));
    uint g = rem / 16, j = rem % 16;
    uint sh = (uint)as_type<uint16_t>((ushort)(b[2] | (b[3] << 8)));
    uint ls = ((b[4 + g/2] >> (4*(g%2))) & 0xf) | (((sh >> (2*g)) & 3) << 4);
    float dl = d * ((float)ls - 32.0f);
    uint q = b[8 + 16*g + j];
    float lo = (float)as_type<int8_t>(aux[q & 0xf]);
    float hi = (float)as_type<int8_t>(aux[q >> 4]);
    out[blk*256 + 32*g + j]      = (half)(dl * lo);
    out[blk*256 + 32*g + 16 + j] = (half)(dl * hi);
"""

GRID_NP = {'IQ2_XXS': 'iq2xxs_grid', 'IQ2_XS': 'iq2xs_grid', 'IQ2_S': 'iq2s_grid',
           'IQ3_XXS': 'iq3xxs_grid', 'IQ3_S': 'iq3s_grid', 'IQ1_S': 'iq1s_grid',
           'IQ4_XS': None}
AUX_NP = {'IQ2_XXS': 'ksigns_iq2xs', 'IQ2_XS': 'ksigns_iq2xs', 'IQ2_S': 'ksigns_iq2xs',
          'IQ3_XXS': 'ksigns_iq2xs', 'IQ3_S': 'ksigns_iq2xs',
          'IQ1_S': None, 'IQ4_XS': 'kvalues_iq4nl'}

_kernels = {}
_tables = {}


def _u8(name, arr):
    key = f'{name}_u8'
    if key not in _tables:
        _tables[key] = mx.array(np.ascontiguousarray(arr).view(np.uint8).reshape(-1))
    return _tables[key]


def _get_kernel(fmt: str):
    if fmt in _kernels:
        return _kernels[fmt]
    src = 'uint tid = thread_position_in_grid.x;\n' + BODY[fmt].replace('BB', str(BLOCK_BYTES[fmt]))
    _kernels[fmt] = mx.fast.metal_kernel(
        name=f'iq_deq_{fmt.lower()}',
        input_names=['data', 'grid', 'aux'],
        output_names=['out'],
        source=src,
    )
    return _kernels[fmt]


def dequant(fmt: str, data: mx.array) -> mx.array:
    """data: uint8 (nb*BB,) -> fp16 (nb*256,)."""
    nb = data.shape[0] // BLOCK_BYTES[fmt]
    gname = GRID_NP[fmt]
    grid = _u8(gname, np.load(BASE + gname + '.npy')) if gname else mx.zeros((8,), mx.uint8)
    aname = AUX_NP[fmt]
    aux = _u8(aname, np.load(BASE + aname + '.npy')) if aname else mx.zeros((8,), mx.uint8)
    k = _get_kernel(fmt)
    threads = nb * 128 if fmt == 'IQ4_XS' else nb * 256
    (out,) = k(inputs=[data, grid, aux], grid=(threads, 1, 1), threadgroup=(256, 1, 1),
               output_shapes=[(nb * 256,)], output_dtypes=[mx.float16])
    return out


if __name__ == '__main__':
    import sys
    sys.path.insert(0, BASE)
    from gguf import GGUFReader
    import iq_decode_np as npd

    r = GGUFReader(BASE + 'Qwen3.8-27B-UD-Q2_K_XL.gguf')
    picks = {}
    for t in r.tensors:
        tn = t.tensor_type.name
        if tn in BODY and tn not in picks:
            picks[tn] = t
    ok = True
    for tn, t in picks.items():
        raw = np.frombuffer(t.data, dtype=np.uint8).reshape(-1, BLOCK_BYTES[tn])
        ref = npd.DEQUANT[tn](raw).reshape(-1).astype(np.float16)
        out = dequant(tn, mx.array(raw.reshape(-1)))
        got = np.asarray(out, dtype=np.float16).reshape(-1)
        diff = float(np.abs(got.astype(np.float32) - ref.astype(np.float32)).max())
        ok &= diff == 0
        print(f"{'OK ' if diff == 0 else 'FAIL'} {tn:8s} {t.name:40s} max abs diff {diff:.3e}")
    print('ALL BIT-EXACT (fp16)' if ok else 'MISMATCH')
