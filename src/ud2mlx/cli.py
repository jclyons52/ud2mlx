"""ud2mlx CLI: reproduce unsloth dynamic GGUF quants as native MLX models."""
COMMANDS = {
    "capture-hessians": ("capture_hessians",
                         "capture activation Hessians from the fp16 base"),
    "gptq-direct": ("gptq_direct",
                    "GPTQ with real Hessians -> final MLX weights directly"),
    "imatrix-direct": ("direct_quantize",
                       "imatrix-weighted affine quant -> final MLX weights"),
    "build-grid": ("build_imatrix_quant",
                   "legacy: importance-weighted bf16 grid checkpoint"),
    "convert": ("convert_gguf_to_mlx",
                "legacy: RTN convert a grid/quantized checkpoint to MLX"),
    "dequant-gguf": ("dequant_gguf_to_hf",
                     "dequantize a GGUF to an HF bf16 checkpoint"),
    "ppl": ("mlx_seq_ppl",
            "llama.cpp-compatible perplexity eval for an MLX model"),
    "prep-eval": ("make_wikitext_txt",
                  "build plain-text eval file from wikitext-2 jsonl"),
}

HELP = """ud2mlx - reproduce unsloth dynamic GGUF quants as native MLX models

commands:
{commands}

run `ud2mlx <command> --help` for per-command options."""


def main(argv=None):
    if argv is None:
        import sys
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        width = max(len(c) for c in COMMANDS)
        rows = "\n".join(f"  {name:<{width}}  {help_}"
                         for name, (_, help_) in COMMANDS.items())
        print(HELP.format(commands=rows))
        return
    cmd = argv[0]
    if cmd not in COMMANDS:
        raise SystemExit(
            f"ud2mlx: unknown command '{cmd}' "
            f"(one of: {', '.join(COMMANDS)})")
    import importlib
    mod = importlib.import_module(f"ud2mlx.{COMMANDS[cmd][0]}")
    mod.main(argv[1:])


if __name__ == "__main__":
    main()
