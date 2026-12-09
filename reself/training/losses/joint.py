import torch
import torch.nn as nn

from .common import CameraLoss, PointLoss
from reself.geometry.utils.geometry import homogenize_points, se3_inverse


class JointLoss(nn.Module):
    def __init__(
        self,
        camera_weight=0.1,
        uem_motion_weight=0.05,
    ):
        super().__init__()
        self.point_scale = PointLoss()
        self.camera_loss = CameraLoss()
        self.camera_weight = camera_weight
        self.uem_motion_weight = uem_motion_weight

    def prepare_gt(self, gt):
        gt_pts = torch.stack([view["pts3d"] for view in gt], dim=1)
        masks = torch.stack([view["valid_mask"] for view in gt], dim=1)
        poses = torch.stack([view["camera_pose"] for view in gt], dim=1)
        intrinsics = torch.stack([view["camera_intrinsics"] for view in gt], dim=1)
        imgs = torch.stack([view["img"] for view in gt], dim=1)

        valid_batch = masks.sum(dim=(-1, -2, -3)) > 0
        norm_factor = torch.ones(gt_pts.shape[0], device=gt_pts.device, dtype=gt_pts.dtype)

        raw_extrinsics = se3_inverse(poses)
        raw_local_pts = torch.einsum(
            "bnij,bnhwj->bnhwi",
            raw_extrinsics,
            homogenize_points(gt_pts),
        )[..., :3]

        if valid_batch.sum() > 0:
            all_pts = raw_local_pts[valid_batch].clone()
            all_pts[~masks[valid_batch]] = 0
            all_pts = all_pts.reshape(valid_batch.sum(), gt_pts.shape[1], -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor_valid = all_dis.sum(dim=(-1, -2)) / (
                masks[valid_batch].float().sum(dim=(-1, -2, -3)) + 1e-8
            )
            norm_factor[valid_batch] = norm_factor_valid

        w2c_target = se3_inverse(poses[:, 0])
        gt_pts = torch.einsum("bij,bnhwj->bnhwi", w2c_target, homogenize_points(gt_pts))[..., :3]
        poses = torch.einsum("bij,bnjk->bnik", w2c_target, poses)

        gt_pts = gt_pts / norm_factor[:, None, None, None, None]
        pose_translation = poses[..., :3, 3] / norm_factor.view(-1, 1, 1)
        poses = torch.cat(
            [
                torch.cat([poses[..., :3, :3], pose_translation.unsqueeze(-1)], dim=-1),
                poses[..., 3:, :],
            ],
            dim=-2,
        )

        extrinsics = se3_inverse(poses)
        gt_local_pts = torch.einsum("bnij,bnhwj->bnhwi", extrinsics, homogenize_points(gt_pts))[..., :3]
        return dict(
            imgs=imgs,
            global_points=gt_pts,
            local_points=gt_local_pts,
            valid_masks=masks,
            camera_poses=poses,
            camera_intrinsics=intrinsics,
            dataset_names=gt[0]["dataset"],
            norm_factor=norm_factor,
        )

    def normalize_pred(self, pred, gt):
        local_points = pred["local_points"]
        camera_poses = pred["camera_poses"]
        masks = gt["valid_masks"]

        all_pts = local_points.clone()
        all_pts[~masks] = 0
        all_pts = all_pts.reshape(local_points.shape[0], local_points.shape[1], -1, 3)
        all_dis = all_pts.norm(dim=-1)
        norm_factor = all_dis.sum(dim=(-1, -2)) / (masks.float().sum(dim=(-1, -2, -3)) + 1e-8)

        pred = dict(pred)
        pred["pred_norm_factor"] = norm_factor
        pred["local_points"] = local_points / norm_factor[..., None, None, None, None]
        if "global_points" in pred and pred["global_points"] is not None:
            pred["global_points"] = pred["global_points"] / norm_factor[..., None, None, None, None]

        camera_translation = camera_poses[..., :3, 3] / norm_factor.view(-1, 1, 1)
        pred["camera_poses"] = torch.cat(
            [
                torch.cat([camera_poses[..., :3, :3], camera_translation.unsqueeze(-1)], dim=-1),
                camera_poses[..., 3:, :],
            ],
            dim=-2,
        )
        return pred

    def estimate_camera_scale(self, pred, gt):
        with torch.no_grad():
            pred_local_pts = pred["local_points"]
            gt_local_pts = gt["local_points"]
            valid_masks = gt["valid_masks"]
            batch, time, height, width, channels = pred_local_pts.shape

            weights = gt_local_pts[..., 2]
            weights = weights.clamp_min(
                0.1
                * (
                    (weights * valid_masks.to(weights.dtype)).mean(dim=(-2, -1), keepdim=True)
                    / valid_masks.to(weights.dtype).mean(dim=(-2, -1), keepdim=True).add(1e-7)
                )
            )
            weights = 1 / (weights + 1e-6)

            xyz_pred_local = self.point_scale.prepare_ROE(
                pred_local_pts.reshape(batch, time, height, width, channels),
                valid_masks.reshape(batch, time, height, width),
                target_size=self.point_scale.local_align_res,
            ).contiguous()
            xyz_gt_local = self.point_scale.prepare_ROE(
                gt_local_pts.reshape(batch, time, height, width, channels),
                valid_masks.reshape(batch, time, height, width),
                target_size=self.point_scale.local_align_res,
            ).contiguous()
            xyz_weights_local = self.point_scale.prepare_ROE(
                weights[..., None].reshape(batch, time, height, width, 1),
                valid_masks.reshape(batch, time, height, width),
                target_size=self.point_scale.local_align_res,
            ).contiguous()[:, :, 0]

            from reself.geometry.utils.alignment import align_points_scale

            scale = align_points_scale(xyz_pred_local, xyz_gt_local, xyz_weights_local)
            scale[scale <= 0] *= -1
            return scale

    def forward(self, pred_raw, gt_raw):
        uem_motion_loss = pred_raw.get("uem_motion_loss")
        if uem_motion_loss is None:
            uem_motion_loss = pred_raw["camera_poses"].new_zeros(())

        if float(self.camera_weight) != 0.0:
            gt = self.prepare_gt(gt_raw)
            pred = self.normalize_pred(pred_raw, gt)
            scale = self.estimate_camera_scale(pred, gt)
            camera_loss, camera_details = self.camera_loss(pred, gt, scale)
            camera_scale = scale.mean()
        else:
            camera_loss = uem_motion_loss.new_zeros(())
            camera_details = {}
            camera_scale = uem_motion_loss.new_zeros(())

        weighted_camera_loss = camera_loss * self.camera_weight
        weighted_uem_motion_loss = uem_motion_loss * self.uem_motion_weight
        final_loss = weighted_camera_loss + weighted_uem_motion_loss

        details = {
            "camera_loss": camera_loss,
            "weighted_camera_loss": weighted_camera_loss,
            "uem_motion_loss": uem_motion_loss,
            "weighted_uem_motion_loss": weighted_uem_motion_loss,
            "camera_scale": camera_scale,
        }
        details.update(camera_details)
        return final_loss, details
