import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import PointLoss, CameraLoss
from reself.geometry.utils.geometry import homogenize_points, se3_inverse
from reself.training.datasets import __METRIC_DATASETS__


class GeometryLoss(nn.Module):
    def __init__(
        self,
        metric_weight=1.0,
        camera_weight=0.1,
    ):
        super().__init__()
        self.point_loss = PointLoss()
        self.camera_loss = CameraLoss()
        self.metric_weight = metric_weight
        self.camera_weight = camera_weight

    def prepare_gt(self, gt):
        gt_pts = torch.stack([view['pts3d'] for view in gt], dim=1)  # [B, N, H, W, 3]
        masks = torch.stack([view['valid_mask'] for view in gt], dim=1)  # [B, N, H, W]
        poses = torch.stack([view['camera_pose'] for view in gt], dim=1)  # [B, N, 4, 4]
        intrinsics = torch.stack([view['camera_intrinsics'] for view in gt], dim=1)  # [B, N, 3, 3]
        imgs = torch.stack([view['img'] for view in gt], dim=1)  # [B, N, 3, H, W]

        valid_batch = masks.sum(dim=(-1, -2, -3)) > 0  # [B]
        norm_factor = torch.ones(gt_pts.shape[0], device=gt_pts.device, dtype=gt_pts.dtype)  # [B]

        # The metric head predicts the scale of local geometry, so the GT target
        # must also be computed in each view's camera frame rather than in world coordinates.
        raw_extrinsics = se3_inverse(poses)  # [B, N, 4, 4]
        raw_local_pts = torch.einsum(
            'bnij, bnhwj -> bnhwi',
            raw_extrinsics,
            homogenize_points(gt_pts),
        )[..., :3]  # [B, N, H, W, 3]

        if valid_batch.sum() > 0:
            all_pts = raw_local_pts[valid_batch].clone()  # [Bv, N, H, W, 3]
            all_pts[~masks[valid_batch]] = 0
            all_pts = all_pts.reshape(valid_batch.sum(), gt_pts.shape[1], -1, 3)  # [Bv, N, HW, 3]
            all_dis = all_pts.norm(dim=-1)  # [Bv, N, HW]
            norm_factor_valid = all_dis.sum(dim=(-1, -2)) / (masks[valid_batch].float().sum(dim=(-1, -2, -3)) + 1e-8)  # [Bv]
            norm_factor[valid_batch] = norm_factor_valid

        raw_local_pts_masked = raw_local_pts.masked_fill(~masks[..., None], 0)
        frame_dis = raw_local_pts_masked.norm(dim=-1).sum(dim=(-1, -2))
        frame_count = masks.float().sum(dim=(-1, -2)).clamp_min(1e-8)
        frame_norm_factor = frame_dis / frame_count
        frame_norm_factor = torch.where(masks.any(dim=(-1, -2)), frame_norm_factor, norm_factor[:, None])

        w2c_target = se3_inverse(poses[:, 0])  # [B, 4, 4]
        gt_pts = torch.einsum('bij, bnhwj -> bnhwi', w2c_target, homogenize_points(gt_pts))[..., :3]  # [B, N, H, W, 3]
        poses = torch.einsum('bij, bnjk -> bnik', w2c_target, poses)  # [B, N, 4, 4]

        gt_pts = gt_pts / norm_factor[:, None, None, None, None]  # [B, N, H, W, 3]
        pose_translation = poses[..., :3, 3] / norm_factor.view(-1, 1, 1)  # [B, N, 3]
        poses = torch.cat(
            [
                torch.cat([poses[..., :3, :3], pose_translation.unsqueeze(-1)], dim=-1),
                poses[..., 3:, :],
            ],
            dim=-2,
        )  # [B, N, 4, 4]

        extrinsics = se3_inverse(poses)  # [B, N, 4, 4]
        gt_local_pts = torch.einsum('bnij, bnhwj -> bnhwi', extrinsics, homogenize_points(gt_pts))[..., :3]  # [B, N, H, W, 3]

        dataset_names = gt[0]['dataset']
        return dict(
            imgs=imgs,
            global_points=gt_pts,
            local_points=gt_local_pts,
            valid_masks=masks,
            camera_poses=poses,
            camera_intrinsics=intrinsics,
            dataset_names=dataset_names,
            norm_factor=norm_factor,
            frame_norm_factor=frame_norm_factor,
        )

    def normalize_pred(self, pred, gt):
        local_points = pred['local_points']  # [B, N, H, W, 3]
        camera_poses = pred['camera_poses']  # [B, N, 4, 4]
        masks = gt['valid_masks']  # [B, N, H, W]

        all_pts = local_points.clone()
        all_pts[~masks] = 0
        all_pts = all_pts.reshape(local_points.shape[0], local_points.shape[1], -1, 3)  # [B, N, HW, 3]
        all_dis = all_pts.norm(dim=-1)  # [B, N, HW]
        norm_factor = all_dis.sum(dim=(-1, -2)) / (masks.float().sum(dim=(-1, -2, -3)) + 1e-8)  # [B]
        frame_norm_factor = all_dis.sum(dim=-1) / masks.float().sum(dim=(-1, -2)).clamp_min(1e-8)

        pred = dict(pred)
        pred['pred_norm_factor'] = norm_factor
        pred['pred_frame_norm_factor'] = frame_norm_factor
        pred['local_points'] = local_points / norm_factor[..., None, None, None, None]  # [B, N, H, W, 3]
        if 'global_points' in pred and pred['global_points'] is not None:
            pred['global_points'] = pred['global_points'] / norm_factor[..., None, None, None, None]  # [B, N, H, W, 3]

        camera_translation = camera_poses[..., :3, 3] / norm_factor.view(-1, 1, 1)  # [B, N, 3]
        camera_poses_normalized = torch.cat(
            [
                torch.cat([camera_poses[..., :3, :3], camera_translation.unsqueeze(-1)], dim=-1),
                camera_poses[..., 3:, :],
            ],
            dim=-2,
        )  # [B, N, 4, 4]
        pred['camera_poses'] = camera_poses_normalized
        return pred

    def metric_loss(self, pred, gt, scale):
        dataset_names = gt['dataset_names']
        metric_batch = [i for i, name in enumerate(dataset_names) if name in __METRIC_DATASETS__]
        if len(metric_batch) == 0:
            return pred['metric'].mean() * 0.0

        pred_metric = pred['metric'][metric_batch]  # [Bm]
        pred_norm_factor = pred['pred_norm_factor'][metric_batch].detach()  # [Bm]
        pred_metric_detached = pred_metric.detach()  # [Bm]
        canonical_norm_factor = pred_norm_factor / pred_metric_detached.clamp_min(1e-8)  # [Bm]
        gt_metric = scale[metric_batch].detach() * gt['norm_factor'][metric_batch] / canonical_norm_factor.clamp_min(1e-8)  # [Bm]
        gt_metric = gt_metric.clamp_min(1e-8)
        return ((torch.log1p(pred_metric) - torch.log1p(gt_metric)) ** 2).mean()

    def forward(self, pred_raw, gt_raw):
        gt = self.prepare_gt(gt_raw)
        pred = self.normalize_pred(pred_raw, gt)

        final_loss = 0.0
        details = {}

        point_loss, point_loss_details, scale = self.point_loss(pred, gt)
        final_loss += point_loss
        details.update(point_loss_details)

        camera_loss, camera_loss_details = self.camera_loss(pred, gt, scale)
        final_loss += camera_loss * self.camera_weight
        details.update(camera_loss_details)

        metric_loss = self.metric_loss(pred, gt, scale)
        final_loss += metric_loss * self.metric_weight
        details['metric_loss'] = metric_loss

        return final_loss, details


class EgoGeometryLoss(GeometryLoss):
    """Stage 1 geometry supervision with per-frame scale and adjacent egomotion."""

    def __init__(
        self,
        metric_weight=1.0,
        camera_weight=0.1,
        frame_metric_weight=0.5,
        scale_consistency_weight=0.05,
        ego_pose_weight=0.02,
        ego_rot_weight=0.05,
    ):
        super().__init__(metric_weight=metric_weight, camera_weight=camera_weight)
        self.frame_metric_weight = frame_metric_weight
        self.scale_consistency_weight = scale_consistency_weight
        self.ego_pose_weight = ego_pose_weight
        self.ego_rot_weight = ego_rot_weight

    def frame_metric(self, pred):
        if pred.get('frame_metric') is not None:
            return pred['frame_metric']
        return pred['metric'][:, None].expand(pred['local_points'].shape[:2])

    def frame_metric_loss(self, pred, gt, scale):
        metric_batch = [i for i, name in enumerate(gt['dataset_names']) if name in __METRIC_DATASETS__]
        if not metric_batch:
            return pred['metric'].mean() * 0.0

        pred_frame_metric = self.frame_metric(pred)[metric_batch]
        pred_frame_norm = pred['pred_frame_norm_factor'][metric_batch].detach()
        canonical_frame_norm = pred_frame_norm / pred_frame_metric.detach().clamp_min(1e-8)
        gt_frame_metric = (
            scale[metric_batch, None].detach()
            * gt['frame_norm_factor'][metric_batch]
            / canonical_frame_norm.clamp_min(1e-8)
        ).clamp_min(1e-8)
        return ((torch.log1p(pred_frame_metric) - torch.log1p(gt_frame_metric)) ** 2).mean()

    def scale_consistency_loss(self, pred, gt):
        if pred['local_points'].shape[1] < 2:
            return pred['metric'].mean() * 0.0

        metric_batch = [i for i, name in enumerate(gt['dataset_names']) if name in __METRIC_DATASETS__]
        if not metric_batch:
            return pred['metric'].mean() * 0.0

        pred_log = torch.log(self.frame_metric(pred)[metric_batch].clamp_min(1e-8))
        gt_log = torch.log(gt['frame_norm_factor'][metric_batch].clamp_min(1e-8))
        return F.huber_loss(
            pred_log[:, 1:] - pred_log[:, :-1],
            (gt_log[:, 1:] - gt_log[:, :-1]).detach(),
            reduction='mean',
            delta=0.05,
        )

    def adjacent_pose_loss(self, pred, gt, scale):
        pred_pose = pred['camera_poses']
        gt_pose = gt['camera_poses']
        batch_size, frame_count = pred_pose.shape[:2]
        if frame_count < 2:
            zero = pred_pose.mean() * 0.0
            return zero, zero

        pred_pose_aligned = pred_pose.clone()
        pred_pose_aligned[..., :3, 3] = pred_pose[..., :3, 3] * scale.view(batch_size, 1, 1)
        pred_rel = se3_inverse(pred_pose_aligned[:, :-1]) @ pred_pose_aligned[:, 1:]
        gt_rel = se3_inverse(gt_pose[:, :-1]) @ gt_pose[:, 1:]
        translation_loss = F.huber_loss(
            pred_rel[..., :3, 3], gt_rel[..., :3, 3], reduction='mean', delta=0.05,
        )
        rotation_error = pred_rel[..., :3, :3].transpose(-1, -2) @ gt_rel[..., :3, :3]
        cosine = (torch.diagonal(rotation_error, dim1=-2, dim2=-1).sum(-1) - 1) / 2
        rotation_loss = torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)).mean()
        return translation_loss, rotation_loss

    def forward(self, pred_raw, gt_raw):
        gt = self.prepare_gt(gt_raw)
        pred = self.normalize_pred(pred_raw, gt)

        point_loss, point_details, scale = self.point_loss(pred, gt)
        camera_loss, camera_details = self.camera_loss(pred, gt, scale)
        metric_loss = self.metric_loss(pred, gt, scale)
        frame_metric_loss = self.frame_metric_loss(pred, gt, scale)
        scale_consistency_loss = self.scale_consistency_loss(pred, gt)
        ego_trans_loss, ego_rot_loss = self.adjacent_pose_loss(pred, gt, scale)
        ego_pose_loss = ego_trans_loss + self.ego_rot_weight * ego_rot_loss

        total = (
            point_loss + self.camera_weight * camera_loss + self.metric_weight * metric_loss
            + self.frame_metric_weight * frame_metric_loss
            + self.scale_consistency_weight * scale_consistency_loss
            + self.ego_pose_weight * ego_pose_loss
        )
        details = {
            **point_details,
            **camera_details,
            'metric_loss': metric_loss,
            'frame_metric_loss': frame_metric_loss,
            'scale_consistency_loss': scale_consistency_loss,
            'ego_trans_loss': ego_trans_loss,
            'ego_rot_loss': ego_rot_loss,
            'ego_pose_loss': ego_pose_loss,
        }
        return total, details
