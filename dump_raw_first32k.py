#!/usr/bin/env python3
"""Dump first N*512 tokens of raw wikitext-2 valid (llama.cpp chunking order)."""
import json

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen3.8-27B")
texts = []
with open("wikitext-2/valid.jsonl") as f:
    for line in f:
        texts.append(json.loads(line)["text"])
ids = tok.encode("\n".join(texts))[: 64 * 512]
print("tokens:", len(ids))
text = tok.decode(ids)
re_ids = tok.encode(text)
assert re_ids[: len(ids)] == list(ids), "roundtrip mismatch"
with open("wikitext-raw-first32k.txt", "w") as f:
    f.write(text)
print("wrote wikitext-raw-first32k.txt")
