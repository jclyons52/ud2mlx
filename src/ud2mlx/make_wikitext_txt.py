#!/usr/bin/env python3
"""Convert wikitext-2 valid.jsonl into plain text for llama.cpp perplexity."""
import json
from pathlib import Path


def main(argv=None):
    src = Path("wikitext-2") / "valid.jsonl"
    dst = Path("wikitext-2-valid-llama.txt")

    out = []
    with open(src) as f:
        for line in f:
            out.append(json.loads(line)["text"])

    with open(dst, "w") as f:
        f.write("\n".join(out))

    print(f"wrote {dst}: {len(out)} docs, {sum(len(t) for t in out)} chars")


if __name__ == "__main__":
    main()
