import numpy as np
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core import sync
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PoseTrajectory3D
from scipy.spatial.transform import Rotation
import torch


def matrix_sequence_to_trajectory(pose_T: np.ndarray) -> PoseTrajectory3D:
    if pose_T.ndim != 3 or pose_T.shape[-2:] != (4, 4):
        raise ValueError(f"Expected pose_T with shape (T, 4, 4), got {pose_T.shape}")
    positions_xyz = pose_T[:, :3, 3]
    quats_xyzw = Rotation.from_matrix(pose_T[:, :3, :3]).as_quat()
    orientations_quat_wxyz = np.concatenate([quats_xyzw[:, 3:4], quats_xyzw[:, :3]], axis=1)
    timestamps = np.arange(pose_T.shape[0], dtype=np.float64)
    return PoseTrajectory3D(
        positions_xyz=positions_xyz,
        orientations_quat_wxyz=orientations_quat_wxyz,
        timestamps=timestamps,
    )


def rotation_6d_to_matrix_pi3_eval(rotation_6d: np.ndarray) -> np.ndarray:
    a1 = rotation_6d[..., 0:3]
    a2 = rotation_6d[..., 3:6]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12, None)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True)
    a2_ortho = a2 - proj * b1
    b2 = a2_ortho / np.clip(np.linalg.norm(a2_ortho, axis=-1, keepdims=True), 1e-12, None)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-1)


def pose9d_to_matrix_pi3_eval(pose9d: np.ndarray) -> np.ndarray:
    if pose9d.ndim != 2 or pose9d.shape[-1] != 9:
        raise ValueError(f"Expected pose9d with shape [T, 9], got {pose9d.shape}")
    pose_T = np.tile(np.eye(4, dtype=np.float64)[None], (pose9d.shape[0], 1, 1))
    pose_T[:, :3, :3] = rotation_6d_to_matrix_pi3_eval(pose9d[:, :6])
    pose_T[:, :3, 3] = pose9d[:, 6:9]
    return pose_T


def traj_repre_to_pose_matrices_pi3_eval(traj_repre: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(traj_repre, torch.Tensor):
        traj_repre = traj_repre.detach().cpu().numpy()
    traj_repre = np.asarray(traj_repre, dtype=np.float64)
    if traj_repre.ndim != 2 or traj_repre.shape[-1] < 9:
        raise ValueError(f"Expected traj_repre with shape [T, >=9], got {traj_repre.shape}")
    return pose9d_to_matrix_pi3_eval(traj_repre[:, :9])


def resolve_alignment_mode(alignment_mode: str) -> tuple[bool, bool]:
    if alignment_mode == "sim3":
        return True, True
    if alignment_mode == "se3":
        return True, False
    if alignment_mode == "none":
        return False, False
    raise ValueError(f"Unknown alignment_mode: {alignment_mode}")


def compute_evo_metrics_from_pose_matrices(
    pred_pose_T: np.ndarray,
    gt_pose_T: np.ndarray,
    alignment_mode: str,
) -> dict[str, float]:
    if pred_pose_T.shape != gt_pose_T.shape:
        raise ValueError(f"Mismatched pose shapes: pred={pred_pose_T.shape}, gt={gt_pose_T.shape}")

    pred_traj = matrix_sequence_to_trajectory(pred_pose_T)
    gt_traj = matrix_sequence_to_trajectory(gt_pose_T)
    pred_traj.timestamps = gt_traj.timestamps
    gt_traj, pred_traj = sync.associate_trajectories(gt_traj, pred_traj)

    align, correct_scale = resolve_alignment_mode(alignment_mode)
    ate_result = main_ape.ape(
        gt_traj,
        pred_traj,
        est_name="traj",
        pose_relation=PoseRelation.translation_part,
        align=align,
        correct_scale=correct_scale,
    )
    rpe_rot_result = main_rpe.rpe(
        gt_traj,
        pred_traj,
        est_name="traj",
        pose_relation=PoseRelation.rotation_angle_deg,
        align=align,
        correct_scale=correct_scale,
        delta=1,
        delta_unit=Unit.frames,
        rel_delta_tol=0.01,
        all_pairs=True,
    )
    rpe_trans_result = main_rpe.rpe(
        gt_traj,
        pred_traj,
        est_name="traj",
        pose_relation=PoseRelation.translation_part,
        align=align,
        correct_scale=correct_scale,
        delta=1,
        delta_unit=Unit.frames,
        rel_delta_tol=0.01,
        all_pairs=True,
    )
    return {
        "ATE": float(ate_result.stats["rmse"]),
        "RPE_trans": float(rpe_trans_result.stats["rmse"]),
        "RPE_rot": float(rpe_rot_result.stats["rmse"]),
    }
