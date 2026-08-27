#!/bin/bash
cd /Users/josephlyons/Projects/jclyons52/ud2mlx
KEEP="model.layers.16.mlp.gate_proj,model.layers.16.mlp.down_proj"
.venv/bin/python diag_hess.py --out diag-hess/A --n-seq 16 --seed 777 --keep "$KEEP" || exit 1
.venv/bin/python diag_hess.py --out diag-hess/B --n-seq 16 --seed 888 --keep "$KEEP" || exit 1
.venv/bin/python diag_analyze.py --a diag-hess/A --b diag-hess/B
