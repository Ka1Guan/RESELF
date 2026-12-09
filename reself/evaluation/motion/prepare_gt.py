"""Build motion evaluation GT for the exact EE4D frames used by geometry evaluation."""

import argparse
import os
import re
from pathlib import Path

import joblib
import torch
from tqdm.auto import tqdm

from reself.paths import motion_data_path
from reself.motion.datasets.canonicalization import canonicalize_trajectory_pi3
from reself.motion.datasets.feats import get_pi3_rootpose_window_data, resolve_traj_feat_path
from reself.motion.datasets.representation_utils import (
    compute_floor_contact_labels,
    repre_to_full_sequence,
    saved_sequence_to_full_sequence,
    saved_sequence_to_repre,
)
from reself.motion.datasets.smpl_utils import get_smpl


DEFAULT_OUT_NAME = "ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_frames80_stepmax10.pkl"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-selection-file", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-name", type=Path, default=Path(DEFAULT_OUT_NAME))
    parser.add_argument("--traj-feat-type", default="raw_cam_traj")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Process the first N sequences. Zero processes all.")
    return parser.parse_args()


def frame_name_to_index(frame_name: str) -> int:
    stem = os.path.splitext(os.path.basename(frame_name.strip()))[0]
    matched = re.search(r"(\d+)$", stem)
    if matched is None:
        raise ValueError(f"Cannot parse frame index from frame name: {frame_name}")
    return int(matched.group(1))


def load_frame_selection(path: str) -> list[tuple[str, list[int]]]:
    rows = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                seq_name, frame_names = line.split("\t", 1)
            except ValueError as exc:
                raise ValueError(f"Invalid line {lineno}: expected '<seq>\\t<frames>'") from exc
            if seq_name in seen:
                raise ValueError(f"Duplicate sequence in frame selection file at line {lineno}: {seq_name}")
            seen.add(seq_name)
            frame_indices = [frame_name_to_index(name) for name in frame_names.split(",") if name.strip()]
            if len(frame_indices) == 0:
                raise ValueError(f"No frames listed for sequence at line {lineno}: {seq_name}")
            if any(b <= a for a, b in zip(frame_indices, frame_indices[1:])):
                raise ValueError(f"Frame indices must be strictly increasing at line {lineno}: {seq_name}")
            rows.append((seq_name, frame_indices))
    return rows


def index_smpl_params(smpl_params: dict, frame_indices: torch.Tensor) -> dict:
    out = {}
    for key, value in smpl_params.items():
        if key == "betas":
            out[key] = value[:1].clone()
        else:
            out[key] = value.index_select(0, frame_indices).clone()
    return out


def validate_inputs(rows, motion_data, traj_payload):
    if not rows:
        raise ValueError("The frame-selection file is empty.")
    trajectories = traj_payload["feats"]
    for seq_name, frames in rows:
        if seq_name not in motion_data or seq_name not in trajectories:
            raise KeyError(f"Missing motion or camera trajectory for {seq_name}.")
        effective_length = min(int(motion_data[seq_name]["num_frames"]), len(trajectories[seq_name]))
        if frames[-1] >= effective_length:
            raise IndexError(f"Frame {frames[-1]} exceeds the available {effective_length} frames in {seq_name}.")
        if len(frames) > 80:
            raise ValueError(f"Expected at most 80 selected frames in {seq_name}, got {len(frames)}.")


def build_selected_gt(seq_name, frame_indices, motion_data, traj_payload, smpl):
    repre_type = "pi3_localroot_beta"
    idx_t = torch.tensor(frame_indices, dtype=torch.long)
    seq_data = motion_data[seq_name]
    floor_height = seq_data["floor_height"]

    seg_smpl_params = index_smpl_params(seq_data["smpl_params"], idx_t)
    seg_aria_traj = seq_data["aria_traj"].index_select(0, idx_t).clone()
    seg_kp3d = seq_data["kp3d"].index_select(0, idx_t).clone()

    seg_aria_traj_T, seg_smpl_params_full = saved_sequence_to_full_sequence(seg_aria_traj, seg_smpl_params, smpl)
    foot_l, foot_r = compute_floor_contact_labels(seg_kp3d[:, :22], floor_height)
    _, can_smpl_params, can_kp3d = canonicalize_trajectory_pi3(
        seg_aria_traj_T, seg_smpl_params_full, seg_kp3d
    )
    raw_pose9d = traj_payload["feats"][seq_name].index_select(0, idx_t).float()
    root_meta = get_pi3_rootpose_window_data(raw_pose9d, traj_payload["meta"]["raw_pose_space"])

    motion, traj = saved_sequence_to_repre(
        repre_type,
        root_meta["canonical_pose9d"],
        can_smpl_params,
        can_kp3d,
        floor_height,
        smpl,
        foot_contacts=torch.stack([foot_l, foot_r], dim=1),
    )
    aria_traj_T, smpl_params_full, _ = repre_to_full_sequence(
        repre_type,
        motion,
        traj,
        smpl,
        seq_data["smpl_params"]["betas"],
        seq_data.get("body_root_offset"),
    )

    return {
        "smpl_params": smpl_params_full,
        "aria_traj_T": aria_traj_T,
        "traj_repre": traj,
        "frame_indices": idx_t,
        "canonical_to_raw_T": root_meta["canonical_to_raw_T"],
    }


def main():
    args = parse_args()
    data_dir = str(args.data_dir)
    out_path = args.out_name
    if not out_path.is_absolute():
        out_path = motion_data_path(args.data_dir) / out_path
    if out_path.exists() and not args.overwrite:
        print(f"GT already exists: {out_path}. Use --overwrite to regenerate.")
        return

    rows = load_frame_selection(args.frame_selection_file)
    if args.limit > 0:
        rows = rows[:args.limit]
    motion_data = torch.load(motion_data_path(args.data_dir) / "ee_val.pt", map_location="cpu", weights_only=False)
    traj_path = resolve_traj_feat_path(data_dir, "val", args.traj_feat_type)
    traj_payload = torch.load(traj_path, map_location="cpu", weights_only=False)
    validate_inputs(rows, motion_data, traj_payload)

    smpl = get_smpl()
    with torch.no_grad():
        all_gt = {
            seq_name: build_selected_gt(seq_name, frames, motion_data, traj_payload, smpl)
            for seq_name, frames in tqdm(rows, desc="Saving frame-selected GT")
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_gt, out_path)
    print(f"Saved {len(all_gt)} GT entries to {out_path}")


if __name__ == "__main__":
    main()
