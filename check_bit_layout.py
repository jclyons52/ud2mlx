#!/usr/bin/env python3
"""Correct unpack: mx.quantize returns (w_q, scales, biases)."""
import struct

import mlx.core as mx

w = mx.array([[1.0, -1.0, 0.0, 3.14159] + [0.25] * 28], dtype=mx.float32)
w_q, scales, biases = mx.quantize(w, group_size=32, bits=2)
print("w_q dtype:", w_q.dtype, "shape:", w_q.shape)
print("scales dtype:", scales.dtype, "shape:", scales.shape)
print("biases dtype:", biases.dtype, "shape:", biases.shape)

word = int(w_q[0][0]) & 0xFFFFFFFF
s = float(scales[0][0])
b = float(biases[0][0])
print("word:", format(word, "032b"))
print("scale:", s, "bias:", b)

dq = [float(x) for x in mx.dequantize(w_q, scales, biases, group_size=32, bits=2)[0].tolist()]
print("dq[:4]:", dq[:4])

# solve q codes: dq = q*s + b  -> q = (dq-b)/s
print("q codes:", [(round((d - b) / s)) for d in dq[:4]])
print("bit fields (LSB-first pairs):", [(word >> (2 * i)) & 3 for i in range(4)])
print("bit fields (MSB-first pairs):", [(word >> (30 - 2 * i)) & 3 for i in range(4)])
