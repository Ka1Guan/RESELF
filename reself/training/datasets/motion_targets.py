import os

import torch

from reself.paths import motion_data_path
from reself.motion.datasets.canonicalization import get_a_canonicalized_segment_pi3
from reself.motion.datasets.representation_utils import (
    _compute_global_body_T,
    saved_sequence_to_repre_pi3_localroot_beta,
)
from reself.motion.datasets.smpl_utils import get_smpl


class MotionTargetBuilder:
    def __init__(
        self,
        data_dir,
        stats_filename="pi3_localroot_beta_ee_train_stats_80window.pt",
        smpl_root=None,
    ):
        self.stats_path = os.environ.get("MOTION_STATS") or os.environ.get("UEM_STATS") or os.path.join(motion_data_path(data_dir), stats_filename)
        stats = torch.load(self.stats_path, map_location="cpu", weights_only=False)
        self.motion_mean = stats["motion_mean"].float()
        self.motion_std = torch.where(stats["motion_std"].float().abs() < 1e-8, torch.ones_like(stats["motion_std"]).float(), stats["motion_std"].float())
        self.smpl = get_smpl(smpl_root=smpl_root).eval()

    def normalize_motion(self, motion):
        return (motion - self.motion_mean.to(motion)) / (self.motion_std.to(motion) + 1e-6)

    def build_motion(self, sequence_data, start_idx, end_idx, root_pose=None):
        segment_data = get_a_canonicalized_segment_pi3(
            sequence_data["smpl_params"],
            sequence_data["aria_traj"],
            sequence_data["kp3d"],
            self.smpl,
            start_idx,
            end_idx,
            sequence_data["floor_height"],
        )
        cond_root_pose = segment_data["can_aria_traj"] if root_pose is None else root_pose
        motion, _ = saved_sequence_to_repre_pi3_localroot_beta(
            cond_root_pose,
            segment_data["can_smpl_params"],
            segment_data["can_kp3d"],
            sequence_data["floor_height"],
            self.smpl,
            foot_contacts=segment_data["foot_contacts"],
        )
        return self.normalize_motion(motion).float()

    def build_online_motion_inputs(self, sequence_data, start_idx, end_idx):
        segment_data = get_a_canonicalized_segment_pi3(
            sequence_data["smpl_params"],
            sequence_data["aria_traj"],
            sequence_data["kp3d"],
            self.smpl,
            start_idx,
            end_idx,
            sequence_data["floor_height"],
        )
        global_body_T, _, left_hand_pca, right_hand_pca = _compute_global_body_T(
            segment_data["can_smpl_params"],
            segment_data["can_kp3d"],
            self.smpl,
        )
        time = global_body_T.shape[0]
        betas = segment_data["can_smpl_params"]["betas"][:1].repeat(time, 1)
        return {
            "global_body_T": global_body_T.float(),
            "left_hand_pca": left_hand_pca.float(),
            "right_hand_pca": right_hand_pca.float(),
            "foot_contacts": segment_data["foot_contacts"].float(),
            "betas": betas.float(),
        }
