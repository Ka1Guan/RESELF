import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from reself.motion.file_io import atomic_torch_save
from reself.paths import motion_data_path
from reself.motion.datasets.representation_utils import matrix_to_pose9d


DEFAULT_MOTION_DATA_DIR = os.environ.get("EE4D_JSM_ROOT") or os.environ.get("DATA_DIR", "data/ee4d_motion")
DEFAULT_SOURCE_DATA_DIR = os.environ.get("EE4D_JSM_ROOT") or os.environ.get("BODYSCENE_DIR", "data/ee4d_bodyscene")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export GT raw camera c2w trajectories from BodyScene camera/info_*.json."
    )
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--motion_data_dir", default=DEFAULT_MOTION_DATA_DIR)
    parser.add_argument("--source_data_dir", default=DEFAULT_SOURCE_DATA_DIR)
    parser.add_argument("--out_path", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Zero processes every sequence.")
    return parser.parse_args()


def resolve_out_path(motion_data_dir, split, out_path):
    if out_path not in [None, ""]:
        return out_path
    return f"{motion_data_path(motion_data_dir)}/reself_gt_raw_cam_traj_{split}_from_ego_extri.pt"


def load_subset_seq_names(source_data_dir, split):
    split_dir = os.path.join(source_data_dir, split)
    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"Subset split directory does not exist: {split_dir}")
    seq_names = {name for name in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, name))}
    if not seq_names:
        raise RuntimeError(f"No sequence directories found under {split_dir}")
    return seq_names


def load_seq_raw_camera_pose9d(source_data_dir, split, seq_name):
    camera_dir = Path(source_data_dir) / split / seq_name / "camera"
    if not camera_dir.exists():
        raise FileNotFoundError(f"Camera directory does not exist: {camera_dir}")

    info_paths = sorted(camera_dir.glob("info_*.json"))
    if not info_paths:
        raise RuntimeError(f"No camera info json files found under {camera_dir}")

    pose_T_list = []
    for expected_output_id, info_path in enumerate(info_paths):
        with info_path.open("r", encoding="utf-8") as handle:
            info = json.load(handle)
        output_frame_id = int(info["output_frame_id"])
        if output_frame_id != expected_output_id:
            raise ValueError(
                f"Unexpected output_frame_id for {seq_name}: "
                f"expected {expected_output_id}, got {output_frame_id}"
            )
        extrinsic_T_cw = np.asarray(info["extrinsic_T_cw"], dtype=np.float32)
        pose_T_list.append(torch.from_numpy(np.linalg.inv(extrinsic_T_cw)))

    return matrix_to_pose9d(torch.stack(pose_T_list, dim=0).float())


def export_gt_raw_cam_traj_from_ego_extri(motion_data_dir, source_data_dir, split, limit):
    del motion_data_dir  # Kept in the API because it determines the default output path.
    subset_seq_names = load_subset_seq_names(source_data_dir, split)
    seq_names = sorted(subset_seq_names)
    if limit > 0:
        seq_names = seq_names[:limit]

    out_feats = {}
    for seq_name in tqdm(seq_names, desc=f"Exporting {split} raw cam traj", dynamic_ncols=True):
        out_feats[seq_name] = load_seq_raw_camera_pose9d(source_data_dir, split, seq_name)

    meta = {
        "feature_name": "gt_raw_cam_traj",
        "feature_kind": "camtraj",
        "representation": "pi3_camera_pose_rot6d_trans",
        "raw_pose_space": "metric_camera_pose_c2w",
        "split": split,
        "source_model": "ee4d_bodyscene_camera_info_direct",
        "source_data_dir": os.path.abspath(source_data_dir),
        "subset_sequence_count": len(subset_seq_names),
        "direct_source": "camera/info_*.json extrinsic_T_cw -> invert to metric_camera_pose_c2w",
    }
    return {"feats": out_feats, "meta": meta}


def main():
    args = parse_args()
    out_path = resolve_out_path(args.motion_data_dir, args.split, args.out_path)
    if os.path.exists(out_path) and not args.overwrite:
        raise FileExistsError(f"Output already exists: {out_path}. Use --overwrite to regenerate.")

    payload = export_gt_raw_cam_traj_from_ego_extri(
        args.motion_data_dir, args.source_data_dir, args.split, args.limit
    )
    out_dir = os.path.dirname(out_path)
    if out_dir not in ["", "."]:
        os.makedirs(out_dir, exist_ok=True)
    atomic_torch_save(payload, out_path)

    print(f"saved_to={out_path}")
    print(f"num_sequences={len(payload['feats'])}")
    sample_key = sorted(payload["feats"])[0] if payload["feats"] else None
    if sample_key is not None:
        print(f"sample_key={sample_key}")
        print(f"sample_num_frames={payload['feats'][sample_key].shape[0]}")
        print(f"subset_sequence_count={payload['meta']['subset_sequence_count']}")


if __name__ == "__main__":
    main()
