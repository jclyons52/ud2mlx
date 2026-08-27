"""Which grid wins on HELD-OUT activation statistics?

H_tr = the 4x512 Hessian the production GPTQ build used (hesseans-test, seed 123)
H_a  = 16x512, seed 777  (bigger calib)
H_b  = 16x512, seed 888  (DISJOINT data = holdout)

Grids: imatrix-weighted RTN | GPTQ(H_tr) | GPTQ(H_a)
Scored against H_b (and in-sample), Hessian loss + plain RMSE.
"""
import argparse, json
import mlx.core as mx, numpy as np
from pathlib import Path

from build_imatrix_quant import build_maps, weighted_quantize
from gptq_run import gptq_grid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="diag-hess/A")
    ap.add_argument("--b", default="diag-hess/B")
    args = ap.parse_args()

    bits_by_hf, imp, counts = build_maps(gguf_path="./Qwen3.8-27B-UD-Q3_K_XL.gguf")
    metaA = json.load(open(f"{args.a}/meta.json"))
    metaB = json.load(open(f"{args.b}/meta.json"))
    metaT = json.load(open("hesseans-test/meta.json"))

    for key in ["model.layers.16.mlp.gate_proj", "model.layers.16.mlp.down_proj"]:
        bits = bits_by_hf[key + ".weight"]
        W = None
        for sn in sorted(Path("./Qwen3.8-27B").glob("model-*.safetensors")):
            d = mx.load(str(sn))
            k = "model.language_model." + key.replace("model.", "", 1) + ".weight"
            if k in d:
                W = np.asarray(d[k].astype(mx.float32), dtype=np.float32)
                break
        H_tr = np.load("hesseans-test/" + metaT["weights"][key])
        H_a = np.load(f"{args.a}/{metaA['weights'][key]}")
        H_b = np.load(f"{args.b}/{metaB['weights'][key]}")

        c = imp[key + ".weight"] / counts[key + ".weight"]
        grids = {
            "imatrix": np.asarray(weighted_quantize(mx.array(W), bits, c).astype(mx.float32)),
            "gptq_Htr(4x512)": gptq_grid(W, H_tr, bits, 0.01),
            "gptq_Ha(16x512)": gptq_grid(W, H_a, bits, 0.01),
        }

        def score(Q, H):
            D = Q - W
            hess = float((D @ H @ D.T).sum()) / D.size
            rmse = float(np.sqrt(((Q - W) ** 2).mean()))
            return hess, rmse

        lmax = float(np.max(np.diag(H_b)))
        lmean = float(np.trace(H_b) / H_b.shape[0])
        print(f"\n== {key}  bits={bits}  shape={W.shape}  "
              f"H_b: max-diag {lmax:.1f}, mean-eig {lmean:.3f}  "
              f"(n={16*512} samples vs I={W.shape[1]} dims)")
        for name, Q in grids.items():
            h_in, _ = score(Q, H_tr if name.startswith("gptq_Htr") else H_a)
            h_hold, rmse = score(Q, H_b)
            print(f"  {name:18s} hess-in-sample {h_in:.4f} | hess-HOLDOUT {h_hold:.4f} | rmse {rmse:.5f}")

if __name__ == "__main__":
    main()
