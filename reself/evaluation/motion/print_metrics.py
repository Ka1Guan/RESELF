"""
Load 3D/semantic metrics from an experiment and print summary (mean ± std).
Usage:
  python -m reself.evaluation.motion.print_metrics --EXP_PATH ./outputs/stage2 [--EVAL_TASK recon] [--all]
"""
import argparse
import os
import joblib
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--EXP_PATH", type=str, required=True)
    parser.add_argument("--EVAL_TASK", type=str, default="recon")
    parser.add_argument("--EVAL_SUFFIX", type=str, default="")
    parser.add_argument("--all", action="store_true", help="Show per-segment metrics too")
    args = parser.parse_args()

    path_3d = f"{args.EXP_PATH}/metrics_3d_ee4d_{args.EVAL_TASK}{args.EVAL_SUFFIX}.pkl"
    path_sem = f"{args.EXP_PATH}/metrics_sem_ee4d_{args.EVAL_TASK}{args.EVAL_SUFFIX}.pkl"

    def print_dict(d, title):
        if not d:
            return
        print(f"\n{'='*60}")
        print(title)
        print("=" * 60)
        for k in sorted(d.keys()):
            if not args.all and "_seg_" in k:
                continue
            v = d[k]
            if np.isscalar(v):
                print(f"  {k}: {v:.6g}")
            else:
                arr = np.asarray(v).flatten()
                print(f"  {k}: {np.mean(arr):.6g} ± {np.std(arr):.6g}  (n={len(arr)})")
        print()

    if os.path.exists(path_3d):
        data = joblib.load(path_3d)
        print_dict(data, "3D metrics (recon)")
    else:
        print(f"3D metrics not found: {path_3d}")

    if os.path.exists(path_sem):
        data = joblib.load(path_sem)
        print_dict(data, "Semantic metrics")
    else:
        print(f"Semantic metrics not found: {path_sem}")


if __name__ == "__main__":
    main()
