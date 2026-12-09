import copy
import os
import sys

import joblib
import numpy as np
import pytorch_lightning as pl
import torch
from loguru import logger
from tqdm.auto import tqdm

from reself.motion.config import get_cfg
from reself.paths import motion_checkpoint_path
from reself.motion.datasets.ee4d_motion_dataset import careful_collate_fn
from reself.motion.datasets.ee4d_motion_dataset import EE4D_Motion_Dataset
from reself.motion.lightning import MotionModule
from reself.motion.utils.torch_utils import to_device

# rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
# resource.setrlimit(resource.RLIMIT_NOFILE, (2048, rlimit[1]))
# torch.multiprocessing.set_sharing_strategy("file_system")
# os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _left_multiply_pose_sequence(world_from_canonical_T: torch.Tensor, pose_T: torch.Tensor) -> torch.Tensor:
    out = pose_T.clone()
    out[:, :3, :3] = world_from_canonical_T[:3, :3][None] @ pose_T[:, :3, :3]
    out[:, :3, 3] = (
        world_from_canonical_T[:3, :3] @ pose_T[:, :3, 3].transpose(0, 1)
    ).transpose(0, 1) + world_from_canonical_T[:3, 3][None]
    return out


def _transform_points(world_from_canonical_T: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    rot = world_from_canonical_T[:3, :3]
    trans = world_from_canonical_T[:3, 3]
    return (rot @ points.transpose(1, 2)).transpose(1, 2) + trans[None, None]


def main():
    device = torch.device("cuda")

    pl.seed_everything(62, workers=True)
    sys.argv = sys.argv + [
        "TRAIN.ONLY_VALIDATE",
        "True",
    ]
    cfg = get_cfg()
    assert cfg.TRAIN.EXP_PATH is not None
    assert os.path.exists(cfg.TRAIN.EXP_PATH)
    assert cfg.TRAIN.EVAL_TASK in ["recon", "gen", "fore"]
    ds_name = "ee4d"
    split = "val"

    # save path
    save_path = f"{cfg.TRAIN.EXP_PATH}/preds_{ds_name}_{cfg.TRAIN.EVAL_TASK}{cfg.TRAIN.EVAL_SUFFIX}.pkl"
    if os.path.exists(save_path):
        print(f"Preds already computed at {save_path}")
        return

    # dataset
    ds_class = {"ee4d": EE4D_Motion_Dataset}[ds_name]
    ds = ds_class(
        data_dir=cfg.DATA.DATA_DIR,
        split=split,
        repre_type=cfg.DATA.REPRE_TYPE,
        cond_img_feat=cfg.DATA.COND_IMG_FEAT,
        cond_traj=cfg.DATA.COND_TRAJ,
        window=cfg.DATA.WINDOW,
        img_feat_type=cfg.DATA.IMG_FEAT_TYPE,
        traj_feat_type=cfg.DATA.TRAJ_FEAT_TYPE,
        cond_betas=cfg.DATA.COND_BETAS,
        stats_filename=cfg.DATA.STATS_FILENAME,
    )

    ckpt_path = cfg.MODEL.CKPT_PATH
    if ckpt_path == "last_ckpt":
        ckpt_path = motion_checkpoint_path(cfg.TRAIN.EXP_PATH)
    model = MotionModule.load_from_checkpoint(ckpt_path, cfg=cfg, map_location="cpu").to(device).eval()

    # --------------------------------------------
    # Batch processing
    # --------------------------------------------
    def process_batch(pred_batch, all_preds):
        B = len(pred_batch)
        pred_batch = careful_collate_fn(pred_batch)

        with torch.inference_mode():
            y = to_device(pred_batch["y"], device)
            x = model.sample(y, B, cond_scale=cfg.TRAIN.COND_SCALE, return_all_pred_xstart=False)
            pred_batch["pred"]["motion"] = to_device(x, "cpu")
            if cfg.TRAIN.EVAL_TASK == "recon" and cfg.DATA.TRAJ_FEAT_TYPE in [
                "pi3_raw_cam_traj", "gt_raw_cam_traj", "raw_cam_traj",
            ]:
                pred_batch["pred"]["traj"] = pred_batch["y"]["traj"].clone()

        pred_mdata = ds.ret_to_full_sequence(pred_batch)
        pred_mdata = to_device(pred_mdata, "cpu")

        for i in range(B):
            seq_name = pred_batch["misc"]["seq_name"][i]
            start_idx = pred_batch["misc"]["start_idx"][i] // 3
            k = f"{seq_name}_start_{start_idx}"
            assert k not in all_preds
            all_preds[k] = {
                "smpl_params": pred_mdata["smpl_params_full"][i],
                "aria_traj_T": pred_mdata["aria_traj_T"][i],
            }
            if "canonical_to_raw_T" in pred_batch["misc"]:
                canonical_to_raw_T = pred_batch["misc"]["canonical_to_raw_T"][i].float()
                all_preds[k]["aria_traj_T_raw"] = _left_multiply_pose_sequence(
                    canonical_to_raw_T, pred_mdata["aria_traj_T"][i].float()
                )
                all_preds[k]["verts_raw"] = _transform_points(canonical_to_raw_T, pred_mdata["verts"][i].float())
                all_preds[k]["canonical_to_raw_T"] = canonical_to_raw_T
        return all_preds

    # --------------------------------------------
    # --------------------------------------------

    all_preds = {}
    batch_size = cfg.TRAIN.EVAL_BATCH_SIZE
    if batch_size < 1:
        raise ValueError(f"TRAIN.EVAL_BATCH_SIZE must be positive, got {batch_size}")
    batch = []

    # We evaluate every 10th sample to make evaluation manageable.
    # Considering the segment_stride of 2 seconds, this will evaluate one 8 second sample every 20 seconds (200 frames).
    if cfg.TRAIN.EVAL_SAMPLE_INDICES:
        sample_indices = list(cfg.TRAIN.EVAL_SAMPLE_INDICES)
    else:
        if cfg.TRAIN.EVAL_SAMPLE_STRIDE < 1:
            raise ValueError(
                f"TRAIN.EVAL_SAMPLE_STRIDE must be positive, got {cfg.TRAIN.EVAL_SAMPLE_STRIDE}"
            )
        sample_indices = range(0, len(ds), cfg.TRAIN.EVAL_SAMPLE_STRIDE)
    if cfg.TRAIN.EVAL_MAX_SAMPLES >= 0:
        sample_indices = list(sample_indices)[: cfg.TRAIN.EVAL_MAX_SAMPLES]

    for idx in tqdm(sample_indices):
        if idx < 0 or idx >= len(ds):
            raise IndexError(f"Evaluation sample index {idx} is outside dataset length {len(ds)}")
        sample = ds[idx]
        sample = ds.process_sample_for_task(sample, cfg.TRAIN.EVAL_TASK)
        batch.append(sample)

        if len(batch) >= batch_size:
            all_preds = process_batch(batch, all_preds)
            batch = []

    if len(batch) > 0:
        all_preds = process_batch(batch, all_preds)
        batch = []

    # dump metric data
    joblib.dump(all_preds, save_path)
    logger.info(f"Preds saved at {save_path}")
    # IPython.embed()


if __name__ == "__main__":
    main()
