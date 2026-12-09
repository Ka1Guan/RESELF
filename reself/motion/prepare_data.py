import argparse
import copy
import json
import os

import joblib
import torch
from loguru import logger
from tqdm.auto import tqdm

import reself.motion.utils.rotation_conversions as rc
from reself.paths import motion_data_path
from reself.motion.datasets.egoego_utils import determine_floor_height_and_contacts
from reself.motion.datasets.egoexo4d_take_dataset import EgoExo4D_Take_Dataset
from reself.motion.datasets.egoexo4d_utils import ego_extri_to_egoego_head_traj, smooth_sequence
from reself.motion.datasets.smpl_utils import evaluate_smpl, get_smpl
from reself.motion.utils.pca_conversions import matrix_to_pca, pca_to_matrix
from reself.motion.utils.rotation_conversions import matrix_to_rotation_6d
from reself.motion.utils.torch_utils import to_device, to_numpy, to_tensor


MIN_SEGMENT_LEN = 20
MAX_VEL_THRESH = 5
MAX_ACC_THRESH = 40
MIN_VEL_STATIC_THRESH = 0.1
ARIA_CALIB_ERROR_THRESH = 0.3
MIN_NUM_CAMS = 3


def get_args():
    parser = argparse.ArgumentParser(description="Build filtered ee_train.pt or ee_val.pt for MotionReconstruction.")
    parser.add_argument("--data_dir", default=os.environ.get("EE4D_JSM_ROOT") or os.environ.get("DATA_DIR", "data/ee4d_motion"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--out_path", default=None)
    parser.add_argument("--limit_takes", type=int, default=0, help="Zero processes the complete split.")
    return parser.parse_args()


def smooth_smpl_sequence(smpl_params):
    def smooth_rotmat(value):
        value = rc.matrix_to_quaternion(value)
        value = rc.standardize_quaternion(smooth_sequence(value))
        value = value / torch.norm(value, dim=-1, keepdim=True)
        return rc.quaternion_to_matrix(value)

    smpl_params["global_orient"] = smooth_rotmat(smpl_params["global_orient"])
    smpl_params["body_pose"] = smooth_rotmat(smpl_params["body_pose"])
    if "left_hand_pose" in smpl_params:
        smpl_params["left_hand_pose"] = smooth_rotmat(smpl_params["left_hand_pose"])
        smpl_params["right_hand_pose"] = smooth_rotmat(smpl_params["right_hand_pose"])
    smpl_params["transl"] = smooth_sequence(smpl_params["transl"])
    return smpl_params


def get_segments(frame_idxs):
    if not frame_idxs:
        return []

    max_frame_num = frame_idxs[-1]
    frame_idx_set = set(frame_idxs)
    left_idx = None
    segments = []
    for idx in range(0, max_frame_num + 1, 3):
        if idx in frame_idx_set:
            if left_idx is None:
                left_idx = idx
            continue
        if left_idx is not None:
            segments.append((left_idx, idx - 3))
            left_idx = None
    if left_idx is not None:
        segments.append((left_idx, max_frame_num))
    return [segment for segment in segments if (segment[1] - segment[0] + 3) // 3 > MIN_SEGMENT_LEN]


def find_good_segments(dataset, take_name, smpl, bdata, aria_traj):
    frame_idxs = sorted(bdata)
    total_video_frames = max(len(frame_idxs), int(dataset.metadata[take_name]["duration_sec"] * 10))
    bboxes = joblib.load(f"{dataset.data_dir}/ee4d_motion/{take_name}/bboxes_clean.pkl")["bboxes"]
    frame_idxs = [
        idx
        for idx in frame_idxs
        if sum(idx in camera_bboxes for camera_bboxes in bboxes.values()) >= MIN_NUM_CAMS
    ]
    if not frame_idxs:
        logger.info(f"{take_name}. No frames with enough visible cameras. Skipping.")
        return None

    segments = get_segments(frame_idxs)
    if not segments:
        logger.info(f"{take_name}. No segments found. Skipping.")
        return None

    all_bad_frames = []
    for start_idx, end_idx in segments:
        seg_bdata = torch.utils.data.default_collate(
            [bdata[frame_id] for frame_id in range(start_idx, end_idx + 3, 3)]
        )
        smpl_params = copy.deepcopy(seg_bdata["final_smpl_params"])
        smpl_params["global_orient"] = rc.rotation_6d_to_matrix(smpl_params["global_orient"])
        smpl_params["body_pose"] = rc.rotation_6d_to_matrix(smpl_params["body_pose"])
        if "left_hand_pose" in smpl_params:
            smpl_params["right_hand_pose"] = pca_to_matrix(
                smpl_params["right_hand_pose"], smpl.right_hand_components
            )
            smpl_params["left_hand_pose"] = pca_to_matrix(
                smpl_params["left_hand_pose"], smpl.left_hand_components
            )

        kp3d, _, _ = evaluate_smpl(smpl, smpl_params)
        kp3d_smooth = smooth_sequence(kp3d[:, :22])
        kp3d_vel = (kp3d_smooth[1:] - kp3d_smooth[:-1]) * 10
        kp3d_acc = (kp3d_vel[1:] - kp3d_vel[:-1]) * 10
        kp3d_vel = torch.cat([kp3d_vel, kp3d_vel[-1:]], dim=0)
        kp3d_acc = torch.cat([kp3d_acc[:1], kp3d_acc, kp3d_acc[-1:]], dim=0)
        high_vel_idx = kp3d_vel.square().sum(-1).sqrt() > MAX_VEL_THRESH
        high_acc_idx = kp3d_acc.square().sum(-1).sqrt() > MAX_ACC_THRESH

        kp3d_smooth = smooth_sequence(smooth_sequence(kp3d[:, :22]))
        kp3d_vel = (kp3d_smooth[1:] - kp3d_smooth[:-1]) * 10
        kp3d_vel = torch.cat([kp3d_vel, kp3d_vel[-1:]], dim=0)
        kp3d_vel = kp3d_vel.square().sum(-1).sqrt().max(-1).values
        kp3d_vel = torch.nn.functional.max_pool1d(kp3d_vel[None], kernel_size=15, stride=1, padding=7)[0]
        static_idx = kp3d_vel < MIN_VEL_STATIC_THRESH

        aria_transl = torch.stack(
            [aria_traj[frame_id][:3, 3] for frame_id in range(start_idx, end_idx + 3, 3)]
        )
        bad_aria_calib_idx = (kp3d[:, 23] - aria_transl).square().sum(-1).sqrt() > ARIA_CALIB_ERROR_THRESH
        bad_frames = (high_vel_idx | high_acc_idx).any(-1) | static_idx | bad_aria_calib_idx
        all_bad_frames.extend(i * 3 + start_idx for i, bad in enumerate(bad_frames) if bad)

    good_frames = list(set(frame_idxs) - set(all_bad_frames))
    segments = get_segments(good_frames)
    remaining_frames = sum((end - start + 3) // 3 for start, end in segments)
    logger.info(f"{take_name}. Retained {100 * remaining_frames / total_video_frames} percent of frames")
    return segments


def process_take(args, dataset, take_name):
    bdata_path = f"{args.data_dir}/ee4d_motion/{take_name}/multiview_optim_2.pkl"
    if not os.path.exists(bdata_path):
        logger.info(f"{take_name}. Multiview optim does not exist. Skipping.")
        return None
    bdata = to_tensor(joblib.load(bdata_path))
    smpl = get_smpl().to(torch.device("cpu"))
    aria_traj = to_device(
        to_tensor(ego_extri_to_egoego_head_traj(dataset.get_ego_extri_directly(take_name))),
        torch.device("cpu"),
    )
    segments = find_good_segments(dataset, take_name, smpl, bdata, aria_traj)
    if segments is None:
        return None

    ret = {}
    for start_idx, end_idx in segments:
        frame_idxs = list(range(start_idx, end_idx + 3, 3))
        seg_aria_traj = torch.stack([aria_traj[frame_id] for frame_id in frame_idxs])
        seg_bdata = torch.utils.data.default_collate([bdata[frame_id] for frame_id in frame_idxs])
        smpl_params = copy.deepcopy(seg_bdata["final_smpl_params"])
        smpl_params["global_orient"] = rc.rotation_6d_to_matrix(smpl_params["global_orient"])
        smpl_params["body_pose"] = rc.rotation_6d_to_matrix(smpl_params["body_pose"])
        if "left_hand_pose" in smpl_params:
            smpl_params["right_hand_pose"] = pca_to_matrix(
                smpl_params["right_hand_pose"], smpl.right_hand_components
            )
            smpl_params["left_hand_pose"] = pca_to_matrix(
                smpl_params["left_hand_pose"], smpl.left_hand_components
            )
        smpl_params = smooth_smpl_sequence(smpl_params)
        kp3d, _, _ = evaluate_smpl(smpl, smpl_params)
        floor_height, _, _ = determine_floor_height_and_contacts(to_numpy(kp3d), fps=10)

        smpl_params["global_orient"] = matrix_to_rotation_6d(smpl_params["global_orient"])
        smpl_params["body_pose"] = matrix_to_rotation_6d(smpl_params["body_pose"])
        if not torch.allclose(smpl_params["betas"], smpl_params["betas"][0:1]):
            raise ValueError(f"SMPL betas change within {take_name}[{start_idx}:{end_idx}]")
        smpl_params["betas"] = smpl_params["betas"][:1]
        if "left_hand_pose" in smpl_params:
            smpl_params["left_hand_pose"] = matrix_to_pca(
                smpl_params["left_hand_pose"], smpl.left_hand_components
            )
            smpl_params["right_hand_pose"] = matrix_to_pca(
                smpl_params["right_hand_pose"], smpl.right_hand_components
            )

        seg_aria_traj = torch.cat(
            [matrix_to_rotation_6d(seg_aria_traj[:, :3, :3]), seg_aria_traj[:, :3, 3]], dim=1
        )
        ret[f"{take_name}___{start_idx}___{end_idx}"] = {
            "start_idx": start_idx,
            "end_idx": end_idx,
            "aria_traj": seg_aria_traj,
            "smpl_params": smpl_params,
            "kp3d": kp3d[:, :76],
            "body_root_offset": kp3d[0, 0] - smpl_params["transl"][0],
            "floor_height": floor_height,
            "num_frames": seg_aria_traj.shape[0],
        }
    logger.info(f"{take_name}. Done.")
    return ret


def save_segment_data():
    args = get_args()
    with open(f"{args.data_dir}/annotations/splits.json", "r", encoding="utf-8") as handle:
        take_uids = json.load(handle)["split_to_take_uids"][args.split]
    if args.limit_takes > 0:
        take_uids = take_uids[: args.limit_takes]

    dataset = EgoExo4D_Take_Dataset(args.data_dir, lowres=True)
    out_file = args.out_path or f"{motion_data_path(args.data_dir)}/ee_{args.split}.pt"
    if os.path.exists(out_file) and not args.overwrite:
        logger.info(f"{out_file} exists. Use --overwrite to regenerate.")
        return

    out_dict = {}
    for take_uid in tqdm(take_uids):
        take_name = dataset.uid2name[take_uid]
        if take_name not in dataset.metadata:
            continue
        if dataset.metadata[take_name]["parent_task_name"] == "Rock Climbing":
            continue
        ret = process_take(args, dataset, take_name)
        if ret is not None:
            out_dict.update(ret)

    out_dir = os.path.dirname(out_file)
    if out_dir not in ["", "."]:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(out_dict, out_file)
    logger.info(f"Saved {len(out_dict)} sequences to {out_file}")


if __name__ == "__main__":
    save_segment_data()
