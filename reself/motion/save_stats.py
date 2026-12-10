import argparse
import os
import sys

import torch
from loguru import logger
from tqdm.auto import tqdm

from reself.motion.file_io import atomic_torch_save
from reself.paths import motion_data_path
from reself.motion.config import get_cfg
from reself.motion.datasets.ee4d_motion_dataset import EE4D_Motion_Dataset


def main():
    parser = argparse.ArgumentParser(description="Compute standalone UEM motion/trajectory normalization stats.")
    parser.add_argument("--overwrite", action="store_true")
    runtime_args, cfg_args = parser.parse_known_args()
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *cfg_args]
        cfg = get_cfg()
    finally:
        sys.argv = old_argv
    data_dir = cfg.DATA.DATA_DIR
    repre_type = cfg.DATA.REPRE_TYPE
    stats_filename = cfg.DATA.STATS_FILENAME or f"{repre_type}_ee_train_stats.pt"
    out_file = stats_filename if os.path.isabs(stats_filename) else f"{motion_data_path(data_dir)}/{stats_filename}"

    if os.path.exists(out_file) and not runtime_args.overwrite:
        logger.info(f"{out_file} exists. Use --overwrite to regenerate.")
        return

    dataset = EE4D_Motion_Dataset(
        data_dir=data_dir,
        split="train",
        repre_type=repre_type,
        cond_traj=cfg.DATA.COND_TRAJ,
        cond_img_feat=False,
        window=cfg.DATA.WINDOW,
        img_feat_type="clip_all",
        traj_feat_type=cfg.DATA.TRAJ_FEAT_TYPE,
        do_normalization=False,
        cond_betas=cfg.DATA.COND_BETAS,
        bodyscene_dir=cfg.DATA.BODYSCENE_DIR,
    )

    all_motion = []
    all_traj = []
    for sample in tqdm(dataset, desc=f"Saving stats for {repre_type}"):
        valid_frames = sample["y"]["valid_frames"].bool()
        all_motion.append(sample["misc"]["motion"][valid_frames])
        all_traj.append(sample["misc"]["traj"][valid_frames])

    all_motion = torch.cat(all_motion, dim=0)
    all_traj = torch.cat(all_traj, dim=0)
    stats = {
        "motion_mean": all_motion.mean(dim=0),
        "motion_std": all_motion.std(dim=0),
        "motion_min": all_motion.min(dim=0).values,
        "motion_max": all_motion.max(dim=0).values,
        "traj_mean": all_traj.mean(dim=0),
        "traj_std": all_traj.std(dim=0),
        "traj_min": all_traj.min(dim=0).values,
        "traj_max": all_traj.max(dim=0).values,
    }

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    atomic_torch_save(stats, out_file)
    logger.info(f"Saved stats to {out_file}")


if __name__ == "__main__":
    main()
