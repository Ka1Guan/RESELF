"""Generate validation GT for the contiguous windows used by offline motion evaluation."""
import argparse
import os
import sys
import joblib
from tqdm.auto import tqdm

from reself.paths import motion_data_path
from reself.motion.config import get_cfg
from reself.motion.datasets.ee4d_motion_dataset import EE4D_Motion_Dataset
from reself.motion.utils.torch_utils import careful_collate_fn

DEFAULT_GT_OUT_NAME = "ee4d_bodyscene_val_gt_for_evaluation_20window.pkl"
PI3_LOCALROOT_GT_OUT_NAME = "ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_20window.pkl"


def main():
    parser = argparse.ArgumentParser(description="Generate validation GT keyed like offline motion predictions.")
    parser.add_argument("--out_name", default=DEFAULT_GT_OUT_NAME)
    parser.add_argument("--overwrite", action="store_true")
    runtime_args, cfg_args = parser.parse_known_args()
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *cfg_args]
        cfg = get_cfg()
    finally:
        sys.argv = old_argv
    out_name = runtime_args.out_name
    if out_name == DEFAULT_GT_OUT_NAME and cfg.TRAIN.EVAL_GT_FILENAME not in [None, ""]:
        out_name = cfg.TRAIN.EVAL_GT_FILENAME
    if out_name == DEFAULT_GT_OUT_NAME and cfg.DATA.REPRE_TYPE == "pi3_localroot_beta":
        out_name = PI3_LOCALROOT_GT_OUT_NAME
    data_dir = cfg.DATA.DATA_DIR
    save_path = f"{motion_data_path(data_dir)}/{out_name}"

    if os.path.exists(save_path) and not runtime_args.overwrite:
        print(f"GT already exists: {save_path}. Use --overwrite to regenerate.")
        return

    ds = EE4D_Motion_Dataset(
        data_dir=data_dir,
        split="val",
        repre_type=cfg.DATA.REPRE_TYPE,
        cond_img_feat=cfg.DATA.COND_IMG_FEAT,
        cond_traj=cfg.DATA.COND_TRAJ,
        window=cfg.DATA.WINDOW,
        img_feat_type=cfg.DATA.IMG_FEAT_TYPE,
        traj_feat_type=cfg.DATA.TRAJ_FEAT_TYPE,
        cond_betas=cfg.DATA.COND_BETAS,
        bodyscene_dir=cfg.DATA.BODYSCENE_DIR,
        stats_filename=cfg.DATA.STATS_FILENAME,
    )

    all_gt = {}
    for idx in tqdm(range(0, len(ds), 10), desc="Saving GT"):
        batch = careful_collate_fn([ds[idx]])
        mdata = ds.ret_to_full_sequence(batch)

        seq_name = batch["misc"]["seq_name"][0]
        start_idx = batch["misc"]["start_idx"][0] // 3
        k = f"{seq_name}_start_{start_idx}"
        assert k not in all_gt
        all_gt[k] = {
            "smpl_params": mdata["smpl_params_full"][0],
            "aria_traj_T": mdata["aria_traj_T"][0],
            "traj_repre": batch["misc"]["traj"][0],
        }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(all_gt, save_path)
    print(f"Saved {len(all_gt)} GT segments to {save_path}")


if __name__ == "__main__":
    main()
