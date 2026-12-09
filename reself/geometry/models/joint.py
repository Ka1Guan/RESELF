import math
import os

import torch
import torch.nn as nn

from .scene import SceneModel
from reself.paths import motion_checkpoint_path, motion_data_path, MOTION_CONFIG, ROOT, OUTPUTS


from reself.motion.datasets.feats import PI3_CAMERA_TO_UEM_HEAD_ROT
from reself.motion.datasets.representation_utils import pi3_camtraj_to_traj_repre
from reself.motion.config import get_cfg_defaults
from reself.motion.models.reconstruction import MotionReconstruction
from reself.motion.diffusion.factory import create_gaussian_diffusion
from reself.motion.utils.rotation_conversions import matrix_to_rotation_6d


def pi3_camtraj_to_traj_repre_batched(camtraj: torch.Tensor) -> torch.Tensor:
    if camtraj.ndim != 4 or camtraj.shape[-2:] != (4, 4):
        raise ValueError(f"Expected batched Pi3 camtraj with shape (B, T, 4, 4), got {tuple(camtraj.shape)}")
    return torch.stack([pi3_camtraj_to_traj_repre(sequence) for sequence in camtraj], dim=0)


def _clean_std(std: torch.Tensor) -> torch.Tensor:
    return torch.where(std.abs() < 1e-8, torch.ones_like(std), std)


def _cosine_beta_schedule(num_diffusion_timesteps, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        alpha_bar_t1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_bar_t2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2) ** 2
        betas.append(min(1 - alpha_bar_t2 / alpha_bar_t1, max_beta))
    return torch.tensor(betas, dtype=torch.float32)


def _sum_flat(tensor):
    return tensor.sum(dim=list(range(1, len(tensor.shape))))


class MotionLossBridge(nn.Module):
    def __init__(
        self,
        *,
        exp_path=str(OUTPUTS / "stage2"),
        ckpt_path=None,
        stats_path=None,
        stats=None,
        strict_load=False,
        train_uem=False,
        load_checkpoint=True,
        img_condition_mode="register_mean_first1024",
        pi3_token_dim=2048,
        pi3_num_register_tokens=5,
        img_pool_num_heads=8,
        img_pool_dropout=0.0,
    ):
        super().__init__()
        self.exp_path = os.environ.get("MOTION_EXP_DIR") or exp_path or str(OUTPUTS / "stage2")
        self.ckpt_path = ckpt_path or motion_checkpoint_path(self.exp_path)
        self.train_uem = bool(train_uem)
        self.img_condition_mode = img_condition_mode

        cfg = get_cfg_defaults()
        cfg.merge_from_file(str(MOTION_CONFIG))
        data_cfg = cfg.DATA
        model_cfg = cfg.MODEL

        self.window = int(data_cfg.get("WINDOW", 80))
        self.input_feats = 243
        self.traj_cond_dim = int(model_cfg.get("TRAJ_COND_DIM") or 18)
        self.img_feat_dim = int(model_cfg.get("PI3_OUT_DIM", 1024))
        self.img_feat_type = data_cfg.get("IMG_FEAT_TYPE", "pi3_imgreg")
        self.pi3_reg_fusion = model_cfg.get("PI3_REG_FUSION", "offline_mean")
        self.pi3_token_dim = int(pi3_token_dim)
        self.pi3_num_register_tokens = int(model_cfg.get("PI3_NUM_REG_TOKENS", pi3_num_register_tokens))
        self.diffusion_steps = int(model_cfg.get("DIFFUSION_STEPS", 1000))
        if model_cfg.get("NOISE_SCHEDULE", "cosine") != "cosine":
            raise ValueError("MotionLossBridge currently expects the cosine UEM noise schedule.")
        if not bool(model_cfg.get("PREDICT_XSTART", True)):
            raise ValueError("MotionLossBridge currently expects PREDICT_XSTART=True.")

        stats_filename = data_cfg.get("STATS_FILENAME") or "pi3_localroot_beta_ee_train_stats_80window.pt"
        data_dir = os.environ.get("EE4D_JSM_ROOT") or os.environ.get("DATA_DIR") or data_cfg.get("DATA_DIR")
        if not data_dir:
            data_dir = ROOT / "data" / "ee4d_motion"
        self.stats_path = (
            os.environ.get("MOTION_STATS") or os.environ.get("UEM_STATS")
            or stats_path
            or os.path.join(motion_data_path(data_dir), stats_filename)
        )
        if stats is None:
            stats = torch.load(self.stats_path, map_location="cpu", weights_only=False)
        self.register_buffer("traj_mean", stats["traj_mean"].float())
        self.register_buffer("traj_std", _clean_std(stats["traj_std"].float()))
        self.register_buffer("motion_mean", stats["motion_mean"].float())
        self.register_buffer("motion_std", _clean_std(stats["motion_std"].float()))

        betas = _cosine_beta_schedule(self.diffusion_steps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_log_variance_clipped = torch.log(torch.cat([posterior_variance[1:2], posterior_variance[1:]], dim=0))
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(1.0 - betas) / (1.0 - alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("posterior_log_variance_clipped", posterior_log_variance_clipped)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

        self.uem = MotionReconstruction(cfg)
        self.img_token_pool = None
        if self.img_condition_mode == "register_attnpool_2048":
            self.img_token_pool = nn.ModuleDict(
                {
                    "attn": nn.MultiheadAttention(
                        embed_dim=self.img_feat_dim,
                        num_heads=int(img_pool_num_heads),
                        dropout=float(img_pool_dropout),
                        kdim=self.pi3_token_dim,
                        vdim=self.pi3_token_dim,
                        batch_first=True,
                    ),
                }
            )
            self.img_pool_query = nn.Parameter(torch.randn(1, 1, self.img_feat_dim) * 0.02)
        elif self.img_condition_mode not in ["register_mean_first1024", "register_tokens_2048"]:
            raise ValueError(
                "img_condition_mode must be one of "
                "['register_mean_first1024', 'register_attnpool_2048', 'register_tokens_2048'], "
                f"got {self.img_condition_mode}."
            )
        if load_checkpoint:
            self._load_checkpoint(strict_load=strict_load)
        for param in self.uem.parameters():
            param.requires_grad = self.train_uem
        if self.img_token_pool is not None:
            for param in self.img_token_pool.parameters():
                param.requires_grad = self.train_uem
            self.img_pool_query.requires_grad = self.train_uem
        self.train(self.train_uem)

    def _load_checkpoint(self, strict_load=False):
        checkpoint = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        model_state = {}
        for key, value in state_dict.items():
            if key.startswith("model."):
                model_state[key[len("model.") :]] = value
            elif key in self.uem.state_dict():
                model_state[key] = value
        missing, unexpected = self.uem.load_state_dict(model_state, strict=strict_load)
        if missing or unexpected:
            print(
                "[MotionLossBridge] Loaded UEM with "
                f"missing={len(missing)} unexpected={len(unexpected)}."
            )
            if missing:
                print("[MotionLossBridge] Missing keys sample:", missing[:10])
            if unexpected:
                print("[MotionLossBridge] Unexpected keys sample:", unexpected[:10])

    def train(self, mode=True):
        super().train(bool(mode) if self.train_uem else False)
        return self

    def normalize_traj(self, traj):
        return (traj - self.traj_mean.to(device=traj.device, dtype=traj.dtype)) / (
            self.traj_std.to(device=traj.device, dtype=traj.dtype) + 1e-6
        )

    def normalize_motion(self, motion):
        return (motion - self.motion_mean.to(device=motion.device, dtype=motion.dtype)) / (
            self.motion_std.to(device=motion.device, dtype=motion.dtype) + 1e-6
        )

    def build_img_condition(self, hidden_tokens, patch_start_idx):
        reg_tokens = hidden_tokens[:, :, :patch_start_idx]
        if reg_tokens.shape[2] != self.pi3_num_register_tokens:
            raise ValueError(
                f"Expected {self.pi3_num_register_tokens} Pi3 register tokens, "
                f"got {reg_tokens.shape[2]}."
            )

        if self.img_condition_mode == "register_mean_first1024":
            return reg_tokens.mean(dim=2)[..., : self.img_feat_dim]

        if self.img_condition_mode == "register_attnpool_2048":
            if reg_tokens.shape[-1] != self.pi3_token_dim:
                raise ValueError(
                    f"register_attnpool_2048 expects token dim {self.pi3_token_dim}, "
                    f"got {reg_tokens.shape[-1]}."
                )
            batch, time, num_reg, token_dim = reg_tokens.shape
            tokens = reg_tokens.reshape(batch * time, num_reg, token_dim)
            query = self.img_pool_query.to(device=tokens.device, dtype=tokens.dtype).expand(batch * time, -1, -1)
            pooled, _ = self.img_token_pool["attn"](query, tokens, tokens, need_weights=False)
            return pooled[:, 0].reshape(batch, time, self.img_feat_dim)

        if self.img_condition_mode == "register_tokens_2048":
            if reg_tokens.shape[-1] != self.pi3_token_dim:
                raise ValueError(
                    f"register_tokens_2048 expects token dim {self.pi3_token_dim}, "
                    f"got {reg_tokens.shape[-1]}."
                )
            return reg_tokens

        raise RuntimeError(f"Unhandled img_condition_mode: {self.img_condition_mode}")

    def q_sample(self, x_start, timesteps, noise):
        sqrt_alpha = self.sqrt_alphas_cumprod.to(device=x_start.device, dtype=x_start.dtype)[timesteps]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod.to(device=x_start.device, dtype=x_start.dtype)[timesteps]
        return sqrt_alpha.view(-1, 1, 1) * x_start + sqrt_one_minus.view(-1, 1, 1) * noise

    def predict_xstart(self, *, x_t, img_embs, traj, valid_frames, timesteps):
        return self.uem(
            x_t,
            timesteps,
            {
                "traj": traj,
                "img_embs": img_embs,
                "valid_frames": valid_frames,
                "valid_img_embs": valid_frames,
            },
        )

    @torch.no_grad()
    def sample(self, *, img_embs, traj, valid_frames, progress=False):
        del progress
        batch, time = img_embs.shape[:2]
        if time != self.window:
            raise ValueError(f"UEM checkpoint expects {self.window} frames, got {time}.")

        device = img_embs.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            img_embs = img_embs.float()
            traj = self.normalize_traj(traj.float())
            valid_frames = valid_frames.long()
            diffusion = create_gaussian_diffusion(_dict_to_cfg_node({"MODEL": {
                "PREDICT_XSTART": True,
                "DIFFUSION_STEPS": self.diffusion_steps,
                "NOISE_SCHEDULE": "cosine",
            }}))
            return diffusion.p_sample_loop(
                self.uem,
                (batch, time, self.input_feats),
                model_kwargs={
                    "y": {
                        "traj": traj,
                        "img_embs": img_embs,
                        "valid_frames": valid_frames,
                        "valid_img_embs": valid_frames,
                    }
                },
                clip_denoised=False,
                noise=None,
                progress=False,
            )

    def forward(self, *, img_embs, traj, motion, valid_frames):
        batch, time, _ = motion.shape
        if time != self.window:
            raise ValueError(f"UEM checkpoint expects {self.window} frames, got {time}.")

        timesteps = torch.randint(0, self.diffusion_steps, (batch,), device=motion.device)
        noise = torch.randn_like(motion)
        x_t = self.q_sample(motion, timesteps, noise)
        traj = self.normalize_traj(traj.float()).to(dtype=motion.dtype)
        img_embs = img_embs.to(dtype=motion.dtype)
        pred_xstart = self.predict_xstart(
            x_t=x_t,
            img_embs=img_embs,
            traj=traj,
            valid_frames=valid_frames,
            timesteps=timesteps,
        )

        mask = valid_frames.view(batch, time, 1).to(dtype=motion.dtype).expand_as(motion)
        loss_here = _sum_flat(((motion - pred_xstart) * mask) ** 2)
        denom = _sum_flat(mask).clamp_min(1.0)
        return (loss_here / denom).mean()


class JointModel(SceneModel):
    def __init__(
        self,
        pos_type="rope100",
        freeze_encoder=False,
        use_multimodal=True,
        with_prior=False,
        use_checkpoint=True,
        ckpt=None,
        uem_exp_path=str(OUTPUTS / "stage2"),
        uem_ckpt_path=None,
        uem_stats_path=None,
        freeze_pi3=True,
        train_uem=False,
        train_camera_head=True,
        uem_motion_target_mode="online_pi3",
        detach_online_uem_motion=True,
        load_uem_checkpoint=True,
        uem_img_condition_mode="register_mean_first1024",
        motion_stats=None,
    ):
        super().__init__(
            pos_type=pos_type,
            freeze_encoder=freeze_encoder,
            use_multimodal=use_multimodal,
            with_prior=with_prior,
            use_checkpoint=use_checkpoint,
            ckpt=ckpt,
        )
        self.freeze_pi3 = freeze_pi3
        self.train_uem = bool(train_uem)
        self.train_camera_head = bool(train_camera_head)
        self.uem_motion_target_mode = uem_motion_target_mode
        self.detach_online_uem_motion = bool(detach_online_uem_motion)
        if self.uem_motion_target_mode != "online_pi3":
            raise ValueError(
                "uem_motion_target_mode must be 'online_pi3'; "
                f"got {self.uem_motion_target_mode}."
            )
        self.uem_bridge = MotionLossBridge(
            exp_path=uem_exp_path,
            ckpt_path=uem_ckpt_path,
            stats_path=uem_stats_path,
            stats=motion_stats,
            train_uem=self.train_uem,
            load_checkpoint=load_uem_checkpoint,
            img_condition_mode=uem_img_condition_mode,
        )
        if freeze_pi3:
            self._freeze_all_except_camera_head()
        self._set_frozen_modules_eval()

    def _freeze_all_except_camera_head(self):
        for name, param in self.named_parameters():
            trainable = self.train_camera_head and name.startswith("camera_head.")
            trainable = trainable or (self.train_uem and name.startswith("uem_bridge.uem."))
            trainable = trainable or (self.train_uem and name.startswith("uem_bridge.img_token_pool."))
            trainable = trainable or (self.train_uem and name == "uem_bridge.img_pool_query")
            param.requires_grad = trainable

    def _set_frozen_modules_eval(self):
        if self.train_uem:
            self.uem_bridge.train(self.training)
        else:
            self.uem_bridge.eval()
        if not self.freeze_pi3:
            return
        for module in [
            self.encoder,
            self.decoder,
            self.point_decoder,
            self.point_head,
            self.camera_decoder,
            self.metric_decoder,
            self.metric_head,
            self.conf_decoder,
            self.conf_head,
        ]:
            module.eval()
        if not self.train_camera_head:
            self.camera_head.eval()
        if self.use_multimodal:
            for module in [self.depth_encoder, self.ray_embed]:
                module.eval()

    def train(self, mode=True):
        super().train(mode)
        self._set_frozen_modules_eval()
        return self

    def _hidden_to_uem_imgreg(self, hidden, batch, time):
        hidden_tokens = hidden.reshape(batch, time, hidden.shape[1], hidden.shape[2])
        return self.uem_bridge.build_img_condition(hidden_tokens, self.patch_start_idx)

    def _camera_poses_to_uem_pose_and_traj(self, camera_poses):
        with torch.amp.autocast(device_type=camera_poses.device.type, enabled=False):
            camera_poses = camera_poses.float()
            rot_fix = PI3_CAMERA_TO_UEM_HEAD_ROT.to(device=camera_poses.device, dtype=camera_poses.dtype)
            head_pose = camera_poses.clone()
            head_pose[..., :3, :3] = head_pose[..., :3, :3] @ rot_fix
            canonical_pose = torch.linalg.inv(head_pose[:, :1]) @ head_pose
            return canonical_pose, pi3_camtraj_to_traj_repre_batched(canonical_pose)

    def _camera_poses_to_uem_traj(self, camera_poses):
        _, traj = self._camera_poses_to_uem_pose_and_traj(camera_poses)
        return traj

    def _forward_pi3_features(
        self,
        imgs,
        depths=None,
        intrinsics=None,
        with_prior=None,
        mask_add_depth=None,
        mask_add_ray=None,
    ):
        imgs = (imgs - self.image_mean) / self.image_std
        batch, time, _, height, width = imgs.shape
        patch_h = height // self.patch_size
        patch_w = width // self.patch_size

        if with_prior is None:
            with_prior = self.with_prior

        hidden, use_depth_mask, norm_factor = self.encode(
            imgs,
            depths=depths,
            intrinsics=intrinsics,
            with_prior=with_prior,
            mask_add_depth=mask_add_depth,
            mask_add_ray=mask_add_ray,
        )
        hidden, pos = self.decode(hidden, time, height, width)
        outputs = self.forward_head(hidden, pos, batch, time, height, width, patch_h, patch_w, norm_factor)
        outputs["use_depth_mask"] = use_depth_mask
        return outputs, hidden, batch, time

    def _pose_sequence_to_delta(self, pose_T):
        delta_pose_T = pose_T.clone()
        if pose_T.shape[1] > 1:
            delta_pose_T[:, 1:] = torch.linalg.inv(pose_T[:, :-1]) @ pose_T[:, 1:]
        return delta_pose_T

    def _matrix_to_pose9d(self, pose_T):
        return torch.cat([matrix_to_rotation_6d(pose_T[..., :3, :3]), pose_T[..., :3, 3]], dim=-1)

    def _build_online_uem_motion(
        self,
        *,
        canonical_root_pose,
        uem_body_global_T,
        uem_left_hand_pca,
        uem_right_hand_pca,
        uem_foot_contacts,
        uem_betas,
    ):
        dtype = canonical_root_pose.dtype
        device = canonical_root_pose.device
        global_body_T = uem_body_global_T.to(device=device, dtype=dtype)
        left_hand_pca = uem_left_hand_pca.to(device=device, dtype=dtype)
        right_hand_pca = uem_right_hand_pca.to(device=device, dtype=dtype)
        foot_contacts = uem_foot_contacts.to(device=device, dtype=dtype)
        betas = uem_betas.to(device=device, dtype=dtype)

        if canonical_root_pose.shape[-2:] != (4, 4):
            raise ValueError(f"Expected canonical_root_pose to end with (4, 4), got {canonical_root_pose.shape}.")
        if global_body_T.shape[-3:] != (22, 4, 4):
            raise ValueError(f"Expected uem_body_global_T to end with (22, 4, 4), got {global_body_T.shape}.")
        if betas.ndim == 2:
            betas = betas[:, None].expand(-1, canonical_root_pose.shape[1], -1)

        local_T = torch.linalg.inv(canonical_root_pose)[:, :, None] @ global_body_T
        local_rottrans = torch.cat(
            [matrix_to_rotation_6d(local_T[..., :3, :3]), local_T[..., :3, 3]],
            dim=-1,
        ).reshape(canonical_root_pose.shape[0], canonical_root_pose.shape[1], 198)
        root_delta_rottrans = self._matrix_to_pose9d(self._pose_sequence_to_delta(canonical_root_pose))
        motion = torch.cat(
            [
                local_rottrans,
                root_delta_rottrans,
                left_hand_pca,
                right_hand_pca,
                foot_contacts[..., :1],
                foot_contacts[..., 1:2],
                betas,
            ],
            dim=-1,
        )
        return self.uem_bridge.normalize_motion(motion)

    def forward(
        self,
        imgs,
        depths=None,
        intrinsics=None,
        poses=None,
        with_prior=None,
        mask_add_depth=None,
        mask_add_ray=None,
        uem_motion=None,
        uem_valid_frames=None,
        uem_body_global_T=None,
        uem_left_hand_pca=None,
        uem_right_hand_pca=None,
        uem_foot_contacts=None,
        uem_betas=None,
    ):
        del poses
        outputs, hidden, batch, time = self._forward_pi3_features(
            imgs,
            depths=depths,
            intrinsics=intrinsics,
            with_prior=with_prior,
            mask_add_depth=mask_add_depth,
            mask_add_ray=mask_add_ray,
        )

        if uem_motion is not None:
            if uem_valid_frames is None:
                uem_valid_frames = torch.ones(batch, time, dtype=torch.long, device=imgs.device)
            img_embs = self._hidden_to_uem_imgreg(hidden, batch, time).float()
            canonical_root_pose, traj = self._camera_poses_to_uem_pose_and_traj(outputs["camera_poses"])
            if any(
                item is None
                for item in [
                    uem_body_global_T,
                    uem_left_hand_pca,
                    uem_right_hand_pca,
                    uem_foot_contacts,
                    uem_betas,
                ]
            ):
                raise ValueError("online_pi3 UEM motion target mode requires online UEM motion inputs.")
            motion_root_pose = canonical_root_pose.detach() if self.detach_online_uem_motion else canonical_root_pose
            motion = self._build_online_uem_motion(
                canonical_root_pose=motion_root_pose,
                uem_body_global_T=uem_body_global_T,
                uem_left_hand_pca=uem_left_hand_pca,
                uem_right_hand_pca=uem_right_hand_pca,
                uem_foot_contacts=uem_foot_contacts,
                uem_betas=uem_betas,
            )
            if self.detach_online_uem_motion:
                motion = motion.detach()
            outputs["uem_motion_loss"] = self.uem_bridge(
                img_embs=img_embs,
                traj=traj,
                motion=motion.float(),
                valid_frames=uem_valid_frames.long(),
            )
        return outputs

    @torch.no_grad()
    def sample_uem_motion(
        self,
        imgs,
        depths=None,
        intrinsics=None,
        with_prior=None,
        mask_add_depth=None,
        mask_add_ray=None,
        uem_valid_frames=None,
        return_pi3_outputs=False,
    ):
        outputs, hidden, batch, time = self._forward_pi3_features(
            imgs,
            depths=depths,
            intrinsics=intrinsics,
            with_prior=with_prior,
            mask_add_depth=mask_add_depth,
            mask_add_ray=mask_add_ray,
        )
        if uem_valid_frames is None:
            uem_valid_frames = torch.ones(batch, time, dtype=torch.long, device=imgs.device)
        elif uem_valid_frames.shape[1] not in [time, self.uem_bridge.window]:
            raise ValueError(
                f"uem_valid_frames must have length {time} or {self.uem_bridge.window}, "
                f"got {uem_valid_frames.shape[1]}."
            )
        img_embs = self._hidden_to_uem_imgreg(hidden, batch, time)
        canonical_root_pose, traj = self._camera_poses_to_uem_pose_and_traj(outputs["camera_poses"])
        if time > self.uem_bridge.window:
            raise ValueError(f"UEM checkpoint expects at most {self.uem_bridge.window} frames, got {time}.")
        if time < self.uem_bridge.window:
            pad_len = self.uem_bridge.window - time
            img_embs = torch.cat(
                [img_embs, img_embs.new_zeros(batch, pad_len, *img_embs.shape[2:])],
                dim=1,
            )
            traj = torch.cat(
                [traj, traj.new_zeros(batch, pad_len, traj.shape[-1])],
                dim=1,
            )
            if uem_valid_frames.shape[1] == time:
                uem_valid_frames = torch.cat(
                    [uem_valid_frames, uem_valid_frames.new_zeros(batch, pad_len)],
                    dim=1,
                )
        motion = self.uem_bridge.sample(
            img_embs=img_embs,
            traj=traj,
            valid_frames=uem_valid_frames,
        )
        ret = {
            "motion": motion,
            "traj": traj,
            "valid_frames": uem_valid_frames,
            "camera_poses": outputs["camera_poses"],
            "canonical_root_pose": canonical_root_pose,
            "img_embs": img_embs,
        }
        if return_pi3_outputs:
            ret["pi3_outputs"] = outputs
        return ret
