"""Extract all IQ tables from ggml-common.h into .npy files."""
import re
import numpy as np

src = open('/Users/josephlyons/llama.cpp/ggml/src/ggml-common.h').read()


def table(name, dtype, count=None):
    m = re.search(r'GGML_TABLE_BEGIN\(\w+, ' + name + r', \w+\)(.*?)GGML_TABLE_END', src, re.S)
    body = m.group(1)
    vals = re.findall(r'-?0x[0-9a-fA-F]+|(?<![\w.])-?\d+(?![\w.])', body)
    if count:
        assert len(vals) == count, (name, len(vals), count)
    return np.array([int(v, 16) if v.startswith('0x') else int(v) for v in vals], dtype=dtype)


tables = {
    'iq2xxs_grid': table('iq2xxs_grid', np.uint64, 256),
    'iq2xs_grid': table('iq2xs_grid', np.uint64, 512),
    'iq2s_grid': table('iq2s_grid', np.uint64, 1024),
    'iq3xxs_grid': table('iq3xxs_grid', np.uint32, 256),
    'iq3s_grid': table('iq3s_grid', np.uint32, 512),
    'iq1s_grid': table('iq1s_grid', np.uint64, 2048),
    'kvalues_iq4nl': table('kvalues_iq4nl', np.int8, 16),
    'ksigns_iq2xs': table('ksigns_iq2xs', np.uint8, 128),
    'ksigns64': table('ksigns64', np.uint64, 128),
}
for name, arr in tables.items():
    np.save(f'/Users/josephlyons/Projects/jclyons52/ud2mlx/{name}.npy', arr)
    print(f'{name}: {arr.shape} {arr.dtype} first={arr[:2]}')
