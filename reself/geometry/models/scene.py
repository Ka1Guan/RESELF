import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from copy import deepcopy
from safetensors.torch import load_file

from .layers.conv_head import ConvHead
from .layers.camera_head import CameraHead
from .dinov2.layers import Mlp, PatchEmbed
from .layers.attention import FlashAttentionRope
from .layers.block import BlockRope
from .layers.pos_embed import RoPE2D, PositionGetter
from .dinov2.hub.backbones import dinov2_vitl14_reg
from ..utils.geometry import get_pixel, homogenize_points
from .layers.transformer_head import TransformerDecoder, ContextOnlyTransformerDecoder


def freeze_all_params(modules):
    for module in modules:
        for _, param in module.named_parameters():
            param.requires_grad = False


class SceneModel(nn.Module):
    def __init__(
        self,
        pos_type='rope100',
        freeze_encoder=False,
        use_multimodal=True,
        with_prior=False,
        use_checkpoint=True,
        ckpt=None,
    ):
        super().__init__()

        self.use_multimodal = use_multimodal
        self.with_prior = with_prior
        self.use_checkpoint = use_checkpoint

        self.encoder = dinov2_vitl14_reg(pretrained=False)
        self.patch_size = 14
        del self.encoder.mask_token

        self.pos_type = pos_type if pos_type is not None else 'rope100'
        if not self.pos_type.startswith('rope'):
            raise NotImplementedError
        freq = float(self.pos_type[len('rope'):])
        self.rope = RoPE2D(freq=freq)
        self.position_getter = PositionGetter()

        dec_embed_dim = 1024
        dec_num_heads = 16
        mlp_ratio = 4
        dec_depth = 36
        self.decoder = nn.ModuleList([
            BlockRope(
                dim=dec_embed_dim,
                num_heads=dec_num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                drop_path=0.0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU,
                ffn_layer=Mlp,
                init_values=0.01,
                qk_norm=True,
                attn_class=FlashAttentionRope,
                rope=self.rope,
            )
            for _ in range(dec_depth)
        ])
        self.dec_embed_dim = dec_embed_dim

        num_register_tokens = 5
        self.patch_start_idx = num_register_tokens
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, self.dec_embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)

        if self.use_multimodal:
            self.depth_encoder = deepcopy(self.encoder)
            del self.depth_encoder.patch_embed
            self.depth_encoder.patch_embed = PatchEmbed(img_size=224, patch_size=14, in_chans=2, embed_dim=1024)
            self.depth_emb = nn.Parameter(torch.zeros(1, 1, 1024))

            self.ray_embed = PatchEmbed(img_size=224, patch_size=14, in_chans=2, embed_dim=1024)
            nn.init.constant_(self.ray_embed.proj.weight, 0)
            nn.init.constant_(self.ray_embed.proj.bias, 0)

        self.point_decoder = TransformerDecoder(
            in_dim=2 * self.dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
            use_checkpoint=use_checkpoint,
        )
        self.point_head = ConvHead(
            num_features=4,
            dim_in=dec_embed_dim,
            projects=nn.Identity(),
            dim_out=[2, 1],
            dim_proj=1024,
            dim_upsample=[256, 128, 64],
            dim_times_res_block_hidden=2,
            num_res_blocks=2,
            res_block_norm='group_norm',
            last_res_blocks=0,
            last_conv_channels=32,
            last_conv_size=1,
            using_uv=True,
        )

        self.camera_decoder = TransformerDecoder(
            in_dim=2 * self.dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=512,
            rope=self.rope,
            use_checkpoint=use_checkpoint,
        )
        self.camera_head = CameraHead(dim=512)

        self.metric_token = nn.Parameter(torch.randn(1, 1, 2 * self.dec_embed_dim))
        self.metric_decoder = ContextOnlyTransformerDecoder(
            in_dim=2 * self.dec_embed_dim,
            dec_embed_dim=512,
            dec_num_heads=8,
            out_dim=512,
            rope=self.rope,
            use_checkpoint=use_checkpoint,
        )
        self.metric_head = nn.Linear(512, 1)
        nn.init.normal_(self.metric_token, std=1e-6)

        self.conf_decoder = TransformerDecoder(
            in_dim=2 * self.dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
            use_checkpoint=use_checkpoint,
        )
        self.conf_head = ConvHead(
            num_features=4,
            dim_in=dec_embed_dim,
            projects=nn.Identity(),
            dim_out=[1],
            dim_proj=1024,
            dim_upsample=[256, 128, 64],
            dim_times_res_block_hidden=2,
            num_res_blocks=2,
            res_block_norm='group_norm',
            last_res_blocks=0,
            last_conv_channels=32,
            last_conv_size=1,
            using_uv=True,
        )

        image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("image_mean", image_mean)
        self.register_buffer("image_std", image_std)

        if ckpt is not None:
            self._load_checkpoint(ckpt)

    def _load_checkpoint(self, ckpt):
        if ckpt.startswith('hf://'):
            from huggingface_hub import hf_hub_download

            parts = ckpt.removeprefix('hf://').split('/', 2)
            if len(parts) != 3 or not all(parts):
                raise ValueError('Hugging Face checkpoints use hf://<owner>/<repo>/<filename>.')
            ckpt = hf_hub_download(repo_id='/'.join(parts[:2]), filename=parts[2])

        if ckpt.endswith('.safetensors'):
            checkpoint = load_file(ckpt)
        else:
            checkpoint = torch.load(ckpt, weights_only=False, map_location='cpu')
        res = self.load_state_dict(checkpoint, strict=False)
        print(f'[SceneModel] Load checkpoints from {ckpt}: {res}')

    def normalize_depth(self, depths: torch.Tensor, method: str = 'mean'):
        if method not in ['median', 'mean']:
            raise ValueError(f"Invalid normalization method: '{method}'.")

        B, N, H, W = depths.shape
        valid_depths = torch.where(depths > 0, depths, float('nan'))
        valid_depths = valid_depths.view(B, -1)  # [B, N*H*W]
        if method == 'median':
            factors, _ = torch.nanmedian(valid_depths, dim=1)  # [B]
        else:
            factors = torch.nanmean(valid_depths, dim=1)  # [B]
        factors = torch.nan_to_num(factors, nan=1.0)
        normalized_depths = depths / (factors.view(B, 1, 1, 1) + 1e-8)  # [B, N, H, W]
        return normalized_depths, factors

    def encode(
        self,
        imgs,
        depths=None,
        intrinsics=None,
        with_prior=False,
        mask_add_depth=None,
        mask_add_ray=None,
    ):
        B, N, _, H, W = imgs.shape
        device = imgs.device

        imgs = imgs.reshape(B * N, 3, H, W)  # [B*N, 3, H, W]
        hidden = self.encoder(imgs, is_training=True)["x_norm_patchtokens"]  # [B*N, HW, C]

        if not self.use_multimodal:
            return hidden, None, torch.ones(B, device=device, dtype=imgs.dtype)

        if depths is None:
            depths = torch.zeros((B, N, H, W), device=device, dtype=imgs.dtype)  # [B, N, H, W]
        if intrinsics is None:
            intrinsics = torch.eye(3, device=device, dtype=imgs.dtype)[None, None].repeat(B, N, 1, 1)  # [B, N, 3, 3]

        if with_prior:
            if mask_add_depth is None:
                mask_add_depth = torch.ones((B, N), device=device, dtype=torch.bool)  # [B, N]
            if mask_add_ray is None:
                mask_add_ray = torch.ones((B, N), device=device, dtype=torch.bool)  # [B, N]
        else:
            if mask_add_depth is None:
                mask_add_depth = torch.zeros((B, N), device=device, dtype=torch.bool)  # [B, N]
            if mask_add_ray is None:
                mask_add_ray = torch.zeros((B, N), device=device, dtype=torch.bool)  # [B, N]

        with torch.amp.autocast(device_type='cuda', enabled=False):
            normalized_depths, depth_scale = self.normalize_depth(depths, method='mean')
            scale_aug = 0.8 + torch.rand((B,), device=device) * 0.4  # [B]
            normalized_depths = normalized_depths / scale_aug.view(B, 1, 1, 1)  # [B, N, H, W]
            depth_scale = depth_scale * scale_aug  # [B]

            depth_mask = (normalized_depths > 0).float().reshape(B * N, 1, H, W)  # [B*N, 1, H, W]
            normalized_depths = normalized_depths.reshape(B * N, 1, H, W)  # [B*N, 1, H, W]

            pix = torch.from_numpy(get_pixel(H, W).T.reshape(H, W, 3)).to(device=device, dtype=imgs.dtype)
            pix = pix[None].repeat(B, 1, 1, 1)  # [B, H, W, 3]
            rays = torch.einsum('bnij, bhwj -> bnhwi', torch.inverse(intrinsics), pix)[..., :2]  # [B, N, H, W, 2]

            if mask_add_depth.sum() > 0:
                depth_emb = self.depth_encoder(
                    torch.cat([normalized_depths, depth_mask], dim=1),  # [B*N, 2, H, W]
                    is_training=True,
                )["x_norm_patchtokens"] + self.depth_emb
            else:
                depth_emb = torch.zeros_like(hidden)

            if mask_add_ray.sum() > 0:
                ray_emb = self.ray_embed(rays.reshape(B * N, H, W, 2).permute(0, 3, 1, 2))  # [B*N, HW, C]
            else:
                ray_emb = torch.zeros_like(hidden)

            hidden = hidden + depth_emb * mask_add_depth.reshape(B * N, 1, 1)  # [B*N, HW, C]
            hidden = hidden + ray_emb * mask_add_ray.reshape(B * N, 1, 1)  # [B*N, HW, C]

        return hidden, mask_add_depth, depth_scale

    def decode(self, hidden, N, H, W):
        B = hidden.shape[0] // N
        hidden = hidden.reshape(B * N, -1, self.dec_embed_dim)  # [B*N, HW, C]

        register_token = self.register_token.repeat(B, N, 1, 1).reshape(B * N, self.patch_start_idx, self.dec_embed_dim)  # [B*N, R, C]
        hidden = torch.cat([register_token, hidden], dim=1)  # [B*N, R+HW, C]
        hw = hidden.shape[1]

        pos = self.position_getter(B * N, H // self.patch_size, W // self.patch_size, hidden.device)  # [B*N, HW, 2]
        pos_patch = pos + 1
        pos_special = torch.zeros(B * N, self.patch_start_idx, 2, device=hidden.device, dtype=pos.dtype)  # [B*N, R, 2]
        pos = torch.cat([pos_special, pos_patch], dim=1)  # [B*N, R+HW, 2]

        final_output = []
        for i, blk in enumerate(self.decoder):
            if i % 2 == 0:
                hidden = hidden.reshape(B * N, hw, -1)  # [B*N, R+HW, C]
                pos = pos.reshape(B * N, hw, -1)  # [B*N, R+HW, 2]
            else:
                hidden = hidden.reshape(B, N * hw, -1)  # [B, N*(R+HW), C]
                pos = pos.reshape(B, N * hw, -1)  # [B, N*(R+HW), 2]

            hidden = blk(hidden, xpos=pos)
            if i + 1 in [len(self.decoder) - 1, len(self.decoder)]:
                final_output.append(hidden.reshape(B * N, hw, -1))  # [B*N, R+HW, C]

        hidden = torch.cat([final_output[0], final_output[1]], dim=-1)  # [B*N, R+HW, 2C]
        return hidden, pos.reshape(B * N, hw, -1)

    def _chunked_conv_head(self, head, feat, patch_h, patch_w, chunk_size=64):
        BN = feat.shape[0]
        if BN <= chunk_size:
            return head(feat, patch_h=patch_h, patch_w=patch_w)

        outputs = [[] for _ in range(len(head.output_block))]
        for i in range(0, BN, chunk_size):
            chunk_out = head(feat[i:i + chunk_size], patch_h=patch_h, patch_w=patch_w)
            for j, value in enumerate(chunk_out):
                outputs[j].append(value)
        return [torch.cat(parts, dim=0) for parts in outputs]

    def forward_head(self, hidden, pos, B, N, H, W, patch_h, patch_w, norm_factor):
        hw = patch_h * patch_w + self.patch_start_idx

        ret_point = self.point_decoder(hidden, xpos=pos)  # [B*N, R+HW, C]
        ret_camera = self.camera_decoder(hidden, xpos=pos)  # [B*N, R+HW, 512]
        ret_conf = self.conf_decoder(hidden, xpos=pos)  # [B*N, R+HW, C]

        pos_hw = pos.reshape(B, N * hw, -1)  # [B, N*(R+HW), 2]
        ret_metric = self.metric_decoder(
            self.metric_token.repeat(B, 1, 1),  # [B, 1, 2C]
            hidden.reshape(B, N * hw, -1),  # [B, N*(R+HW), 2C]
            xpos=pos_hw[:, 0:1],
            ypos=pos_hw,
        )

        with torch.amp.autocast(device_type='cuda', enabled=False):
            point_feat = ret_point[:, self.patch_start_idx:].float()  # [B*N, HW, C]
            xy, z = self._chunked_conv_head(self.point_head, point_feat, patch_h, patch_w)
            xy = xy.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)  # [B, N, H, W, 2]
            z = z.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)  # [B, N, H, W, 1]

            z = torch.exp(z.clamp(max=15.0))  # [B, N, H, W, 1]
            local_points = torch.cat([xy * z, z], dim=-1)  # [B, N, H, W, 3]
            rays = F.normalize(torch.cat([xy, torch.ones_like(z)], dim=-1), dim=-1)  # [B, N, H, W, 3]

            camera_poses = self.camera_head(
                ret_camera[:, self.patch_start_idx:].float(),
                patch_h,
                patch_w,
            ).reshape(B, N, 4, 4)  # [B, N, 4, 4]

            metric = self.metric_head(ret_metric.float()).reshape(B).exp()  # [B]

            conf_feat = ret_conf[:, self.patch_start_idx:].float()  # [B*N, HW, C]
            conf = self._chunked_conv_head(self.conf_head, conf_feat, patch_h, patch_w)[0]
            conf = conf.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)  # [B, N, H, W, 1]

            points = torch.einsum(
                'bnij, bnhwj -> bnhwi',
                camera_poses,
                homogenize_points(local_points),
            )[..., :3] * metric.view(B, 1, 1, 1, 1)  # [B, N, H, W, 3]

            metric_camera_poses = camera_poses.clone()
            metric_camera_translation = camera_poses[..., :3, 3] * metric.view(B, 1, 1)  # [B, N, 3]
            metric_camera_poses = torch.cat(
                [
                    torch.cat([metric_camera_poses[..., :3, :3], metric_camera_translation.unsqueeze(-1)], dim=-1),
                    metric_camera_poses[..., 3:, :],
                ],
                dim=-2,
            )  # [B, N, 4, 4]
            metric_local_points = local_points * metric.view(B, 1, 1, 1, 1)  # [B, N, H, W, 3]

        return dict(
            points=points,
            local_points=metric_local_points,
            rays=rays,
            conf=conf,
            camera_poses=metric_camera_poses,
            metric=metric,
            norm_factor=norm_factor,
        )

    def forward(
        self,
        imgs,
        depths=None,
        intrinsics=None,
        poses=None,
        with_prior=None,
        mask_add_depth=None,
        mask_add_ray=None,
    ):
        del poses

        imgs = (imgs - self.image_mean) / self.image_std
        B, N, _, H, W = imgs.shape
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size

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
        hidden, pos = self.decode(hidden, N, H, W)
        outputs = self.forward_head(hidden, pos, B, N, H, W, patch_h, patch_w, norm_factor)
        outputs['use_depth_mask'] = use_depth_mask
        return outputs
