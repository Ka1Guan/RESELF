import os

import torch
from loguru import logger
from reself.paths import motion_data_path
from reself.motion.datasets.representation_utils import matrix_to_pose9d, pose9d_to_matrix
from reself.motion.utils.torch_utils import to_tensor

PI3_CAMERA_TO_UEM_HEAD_ROT = torch.tensor(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=torch.float32,
)

PI3_RAW_CAM_TRAJ_FEAT_TYPES = [
    "pi3_raw_cam_traj",
    "gt_raw_cam_traj",
    "raw_cam_traj",
]
PI3_ROOTPOSE_TRAJ_FEAT_TYPES = list(PI3_RAW_CAM_TRAJ_FEAT_TYPES)


def _convert_global_camera_c2w_to_uem_head_c2w(pose_T: torch.Tensor) -> torch.Tensor:
    if pose_T.ndim != 3 or pose_T.shape[-2:] != (4, 4):
        raise ValueError(f"Expected pose_T to have shape (T, 4, 4), got {tuple(pose_T.shape)}")
    rot_fix = PI3_CAMERA_TO_UEM_HEAD_ROT.to(device=pose_T.device, dtype=pose_T.dtype)
    out = pose_T.clone()
    out[:, :3, :3] = out[:, :3, :3] @ rot_fix
    return out


def convert_uem_head_c2w_to_global_camera_c2w(pose_T: torch.Tensor) -> torch.Tensor:
    if pose_T.ndim != 3 or pose_T.shape[-2:] != (4, 4):
        raise ValueError(f"Expected pose_T to have shape (T, 4, 4), got {tuple(pose_T.shape)}")
    rot_fix_t = PI3_CAMERA_TO_UEM_HEAD_ROT.to(device=pose_T.device, dtype=pose_T.dtype).transpose(0, 1)
    out = pose_T.clone()
    out[:, :3, :3] = out[:, :3, :3] @ rot_fix_t
    return out


def resolve_traj_feat_candidates(data_dir: str, split: str, traj_feat_type: str) -> list[str]:
    if traj_feat_type == "vggt_pose":
        return [f"{motion_data_path(data_dir)}/egoview_vggt_pose_{split}.pt"]
    if traj_feat_type == "vggt_camtraj":
        return [f"{motion_data_path(data_dir)}/egoview_vggt_camtraj_{split}.pt"]
    if traj_feat_type == "pi3_camtraj":
        return [f"{motion_data_path(data_dir)}/egoview_pi3_camtraj_{split}.pt"]
    if traj_feat_type in PI3_ROOTPOSE_TRAJ_FEAT_TYPES:
        if traj_feat_type == "gt_raw_cam_traj":
            return [f"{motion_data_path(data_dir)}/egoview_gt_raw_cam_traj_{split}.pt"]
        if traj_feat_type == "pi3_raw_cam_traj":
            return [f"{motion_data_path(data_dir)}/egoview_pi3_raw_cam_traj_{split}.pt"]
        if traj_feat_type == "raw_cam_traj":
            if split == "train":
                return [
                    f"{motion_data_path(data_dir)}/egoview_gt_raw_cam_traj_train.pt",
                    f"{motion_data_path(data_dir)}/egoview_pi3_raw_cam_traj_train.pt",
                ]
            return [
                f"{motion_data_path(data_dir)}/egoview_pi3_raw_cam_traj_val.pt",
                f"{motion_data_path(data_dir)}/egoview_gt_raw_cam_traj_val.pt",
            ]
    raise AttributeError(f"Unknown trajectory feat type: {traj_feat_type}")


def resolve_traj_feat_path(data_dir: str, split: str, traj_feat_type: str) -> str:
    candidates = resolve_traj_feat_candidates(data_dir, split, traj_feat_type)
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def _resolve_pi3_raw_head_pose_T(pose_T: torch.Tensor, raw_pose_space: str):
    if raw_pose_space == "metric_camera_pose_c2w":
        return _convert_global_camera_c2w_to_uem_head_c2w(pose_T)
    if raw_pose_space == "uem_head_pose_c2w":
        return pose_T.clone()
    if raw_pose_space in [None, "", "metric_camera_pose_c2w_canonicalized_by_first_frame"]:
        return None
    raise ValueError(f"Unknown raw_pose_space for raw camera trajectory: {raw_pose_space}")


def canonicalize_pi3_camframe_rootpose_window(pose9d: torch.Tensor, raw_pose_space: str) -> torch.Tensor:
    pose_T = pose9d_to_matrix(pose9d.float())

    if raw_pose_space == "metric_camera_pose_c2w":
        pose_T = _convert_global_camera_c2w_to_uem_head_c2w(pose_T)
        pose_T = torch.linalg.inv(pose_T[:1]) @ pose_T
        return matrix_to_pose9d(pose_T)

    if raw_pose_space in [None, "", "metric_camera_pose_c2w_canonicalized_by_first_frame"]:
        raise ValueError(
            "Missing raw_pose_space metadata for trajectory file. "
            "Expected a raw camera export with raw_pose_space set."
        )

    if raw_pose_space == "uem_head_pose_c2w":
        pose_T = torch.linalg.inv(pose_T[:1]) @ pose_T
        return matrix_to_pose9d(pose_T)

    raise ValueError(f"Unknown raw_pose_space for raw camera trajectory: {raw_pose_space}")


def get_pi3_rootpose_window_data(pose9d: torch.Tensor, raw_pose_space: str) -> dict:
    raw_pose9d = pose9d.clone().float()
    raw_pose_T = pose9d_to_matrix(raw_pose9d)
    canonical_pose9d = canonicalize_pi3_camframe_rootpose_window(raw_pose9d, raw_pose_space)
    canonical_pose_T = pose9d_to_matrix(canonical_pose9d)
    raw_head_pose_T = _resolve_pi3_raw_head_pose_T(raw_pose_T, raw_pose_space)
    canonical_to_raw_T = None
    if raw_head_pose_T is not None:
        canonical_to_raw_T = raw_head_pose_T[0].clone()
    return {
        "raw_pose9d": raw_pose9d,
        "raw_pose_T": raw_pose_T,
        "canonical_pose9d": canonical_pose9d,
        "canonical_pose_T": canonical_pose_T,
        "raw_head_pose_T": raw_head_pose_T,
        "canonical_to_raw_T": canonical_to_raw_T,
        "raw_pose_space": raw_pose_space,
    }


class ImageFeats(object):
    def __init__(self, data_dir, split, img_feat_type):
        self.data_dir = data_dir
        self.split = split
        self.img_feat_type = img_feat_type
        self.load_img_feats()

    def load_img_feats(self):

        if self.img_feat_type in ["dinov2", "dinov2_reg"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_dinov2_{self.split}.pt"
            logger.info(f"Loading dinov2 feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type == "egovideo":
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_egovideo_{self.split}.pt"
            logger.info(f"Loading egovideo feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            self.ego_img_feats = to_tensor(self.ego_img_feats)
            return

        if self.img_feat_type in ["clip_all"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_clip_{self.split}.pt"
            logger.info(f"Loading clip feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type in ["vggt_offline"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_vggt_{self.split}.pt"
            logger.info(f"Loading vggt offline feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type in ["vggt_imgreg"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_vggt_imgreg_{self.split}.pt"
            logger.info(f"Loading vggt imgreg feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type in ["pi3_imgreg"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_pi3_imgreg_{self.split}.pt"
            logger.info(f"Loading pi3 imgreg feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type in ["pi3_regtokens"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_pi3_regtokens_{self.split}.pt"
            logger.info(f"Loading pi3 register tokens from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        if self.img_feat_type in ["dinov2_offline"]:
            processed_path = f"{motion_data_path(self.data_dir)}/egoview_dinov2_offline_{self.split}.pt"
            logger.info(f"Loading dinov2 offline feats from {processed_path}.")
            self.ego_img_feats = torch.load(processed_path, weights_only=False)
            return

        raise AttributeError

    def get_available_seq_names(self):
        if "feats" not in self.ego_img_feats:
            return set()
        return set(self.ego_img_feats["feats"].keys())

    def get_img_feats(self, seq_name, start_idx, end_idx):
        take_name, st, en = seq_name.split("___")
        seq_start_idx = int(start_idx)
        seq_end_idx = int(end_idx)
        take_start_idx = seq_start_idx + int(st)
        take_end_idx = seq_end_idx + int(st)
        assert take_end_idx <= int(en)

        if self.img_feat_type in ["dinov2", "dinov2_reg"]:
            start_idx = take_start_idx // 3
            end_idx = take_end_idx // 3
            embs = (
                self.ego_img_feats["feats"][take_name][start_idx // 2 : end_idx // 2 + 1].clone().float()
            )  # T/2 x 5 x 1024 because dino feats are at 5 fps

            # duplicate the embs to make it 10 fps
            # assert start_idx % 2 == 0
            embs = embs[:, None].repeat(1, 2, 1, 1).flatten(0, 1)  # T x 5 x 1024
            if start_idx % 2 != 0:
                embs = embs[1:]

            if embs.shape[0] == (end_idx - start_idx + 2):  # handle partial segment
                embs = embs[:-1]

            assert embs.shape[0] == (end_idx - start_idx + 1)

            valid_img_embs = torch.ones(embs.shape[0], dtype=torch.long)
            if self.img_feat_type == "dinov2":  # remove register tokens
                embs = embs[:, 0]  # T x 1024
            return embs, valid_img_embs

        if self.img_feat_type == "egovideo":

            take_feats = self.ego_img_feats["feats"][take_name]
            feat_st = self.ego_img_feats["start_frame"][take_name]
            feat_en = self.ego_img_feats["end_frame"][take_name]
            feat_idx = ((feat_st + feat_en) // 2).long()

            q_idx = torch.arange(take_start_idx, take_end_idx + 1, 3, dtype=torch.long)

            # egovideo features are at short video segment level, not per frame
            # duplicate the features to make it per frame
            embs = batched_linear_interpolate(take_feats[None], feat_idx[None], q_idx[None])[0]
            assert embs.shape[0] == (end_idx // 3 - start_idx // 3 + 1)
            embs = torch.nn.functional.normalize(embs.float(), dim=-1)
            valid_img_embs = torch.ones(embs.shape[0], dtype=torch.long)

            return embs, valid_img_embs

        if self.img_feat_type in ["clip_all"]:
            start_idx = take_start_idx // 3
            end_idx = take_end_idx // 3
            embs = self.ego_img_feats["feats"][take_name][start_idx : end_idx + 1].clone().float()
            assert embs.shape[0] == (end_idx - start_idx + 1)
            embs = embs / embs.norm(dim=-1, keepdim=True)
            valid_img_embs = torch.ones(embs.shape[0], dtype=torch.long)
            return embs, valid_img_embs

        if self.img_feat_type in ["vggt_offline", "vggt_imgreg", "pi3_imgreg", "pi3_regtokens"]:
            local_start = seq_start_idx // 3
            local_end = seq_end_idx // 3
            feats = self.ego_img_feats["feats"][seq_name][local_start : local_end + 1].clone().float()
            assert feats.shape[0] == (local_end - local_start + 1), (
                f"Unexpected {self.img_feat_type} feat length for {seq_name}. "
                f"Expected {local_end - local_start + 1}, got {feats.shape[0]}"
            )
            valid_img_embs = torch.ones(feats.shape[0], dtype=torch.long)
            return feats, valid_img_embs

        if self.img_feat_type in ["dinov2_offline"]:
            local_start = seq_start_idx // 3
            local_end = seq_end_idx // 3
            feats = self.ego_img_feats["feats"][seq_name][local_start : local_end + 1].clone().float()
            assert feats.shape[0] == (local_end - local_start + 1), (
                f"Unexpected dinov2_offline feat length for {seq_name}. "
                f"Expected {local_end - local_start + 1}, got {feats.shape[0]}"
            )
            valid_img_embs = torch.ones(feats.shape[0], dtype=torch.long)
            return feats, valid_img_embs
        raise AttributeError


def batched_linear_interpolate(A, t_i, t):
    """
    Efficient batched linear interpolation in PyTorch.

    Args:
        A: Tensor of shape (B, T, D) - batch of time series data.
        t_i: Tensor of shape (B, T) - time points corresponding to A.
        t: Tensor of shape (B, N) - query timestamps to interpolate.

    Returns:
        A_interp: Tensor of shape (B, N, D) - interpolated values.
    """
    B, T, D = A.shape  # Batch size, time steps, feature dimension
    _, N = t.shape  # Number of query points per batch

    # Ensure time steps are sorted
    assert torch.all(t_i[..., :-1] <= t_i[..., 1:]), "t_i must be sorted in increasing order"

    # Find indices where `t` would be inserted in `t_i`
    indices = torch.searchsorted(t_i, t, right=True)  # (B, N)

    # Get lower and upper bounds, clamping to valid indices
    lower_indices = torch.clamp(indices - 1, 0, T - 1)
    upper_indices = torch.clamp(indices, 0, T - 1)

    # Gather corresponding time values and A values
    t_lower = torch.gather(t_i, 1, lower_indices)  # (B, N)
    t_upper = torch.gather(t_i, 1, upper_indices)  # (B, N)
    A_lower = torch.gather(A, 1, lower_indices.unsqueeze(-1).expand(-1, -1, D))  # (B, N, D)
    A_upper = torch.gather(A, 1, upper_indices.unsqueeze(-1).expand(-1, -1, D))  # (B, N, D)

    # Compute interpolation weights
    t_range = (t_upper - t_lower).clamp(min=1e-6)  # Avoid division by zero
    alpha = (t - t_lower) / t_range  # (B, N)

    # Compute interpolated values
    A_interp = (1 - alpha.unsqueeze(-1)) * A_lower + alpha.unsqueeze(-1) * A_upper  # (B, N, D)

    return A_interp


class TrajectoryFeats(object):
    def __init__(self, data_dir, split, traj_feat_type):
        self.data_dir = data_dir
        self.split = split
        self.traj_feat_type = traj_feat_type
        self.load_traj_feats()

    def load_traj_feats(self):
        processed_path = resolve_traj_feat_path(self.data_dir, self.split, self.traj_feat_type)
        if not os.path.exists(processed_path):
            candidates = resolve_traj_feat_candidates(self.data_dir, self.split, self.traj_feat_type)
            raise FileNotFoundError(
                f"Could not find trajectory features for {self.traj_feat_type} split={self.split}. "
                f"Tried: {candidates}"
            )

        self.processed_path = processed_path
        logger.info(f"Loading trajectory feats from {processed_path}.")
        self.traj_feats = torch.load(processed_path, weights_only=False)

        if self.traj_feat_type in PI3_ROOTPOSE_TRAJ_FEAT_TYPES:
            raw_pose_space = self.traj_feats.get("meta", {}).get("raw_pose_space")
            if raw_pose_space in [None, "", "metric_camera_pose_c2w_canonicalized_by_first_frame"]:
                raise ValueError(
                    f"Trajectory file {processed_path} is missing valid raw_pose_space metadata. "
                    "Please re-export the raw camera trajectory file."
                )

    def get_available_seq_names(self):
        if "feats" not in self.traj_feats:
            return set()
        return set(self.traj_feats["feats"].keys())

    def get_rootpose_window(self, seq_name, start_idx, end_idx):
        if self.traj_feat_type not in PI3_ROOTPOSE_TRAJ_FEAT_TYPES:
            raise ValueError(f"{self.traj_feat_type} does not provide pi3 rootpose windows.")

        local_start = int(start_idx) // 3
        local_end = int(end_idx) // 3
        pose9d = self.traj_feats["feats"][seq_name][local_start : local_end + 1].clone().float()
        assert pose9d.shape[0] == (local_end - local_start + 1), (
            f"Unexpected {self.traj_feat_type} feat length for {seq_name}. "
            f"Expected {local_end - local_start + 1}, got {pose9d.shape[0]}"
        )
        raw_pose_space = self.traj_feats.get("meta", {}).get("raw_pose_space")
        window_data = get_pi3_rootpose_window_data(pose9d, raw_pose_space)
        window_data["valid"] = torch.ones(pose9d.shape[0], dtype=torch.long)
        return window_data

    def get_traj_feats(self, seq_name, start_idx, end_idx):
        local_start = int(start_idx) // 3
        local_end = int(end_idx) // 3
        feats = self.traj_feats["feats"][seq_name][local_start : local_end + 1].clone().float()
        assert feats.shape[0] == (local_end - local_start + 1), (
            f"Unexpected {self.traj_feat_type} feat length for {seq_name}. "
            f"Expected {local_end - local_start + 1}, got {feats.shape[0]}"
        )
        if self.traj_feat_type in PI3_ROOTPOSE_TRAJ_FEAT_TYPES:
            window_data = self.get_rootpose_window(seq_name, start_idx, end_idx)
            return window_data["canonical_pose9d"], window_data["valid"]
        valid = torch.ones(feats.shape[0], dtype=torch.long)
        return feats, valid
