import sys
from mlx_kquant.mlx_lm_patch import patch_mlx_lm_load
patch_mlx_lm_load()
sys.path.insert(0, 'src/ud2mlx')
from mlx_seq_ppl import main
main(sys.argv[1:])
