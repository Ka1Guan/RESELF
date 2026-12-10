import argparse
import glob
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from loguru import logger
from PIL import Image
from tqdm.auto import tqdm

from reself.motion.file_io import atomic_torch_save
from reself.paths import motion_data_path
from reself.motion.datasets.egoexo4d_utils import ego_extri_to_egoego_head_traj
from reself.motion.datasets.representation_utils import matrix_to_pose9d
from reself.motion.utils.rotation_conversions import matrix_to_rotation_6d


def parse_args():
    parser = argparse.ArgumentParser(description="Extract offline scene register tokens for motion reconstruction.")
    parser.add_argument("--data_dir", required=True, help="EE4D-JSM data root")
    parser.add_argument("--bodyscene_dir", required=True, help="BodyScene root containing train/val/<seq>/rgb")
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument(
        "--scene_exp_dir",
        required=True,
        help="Stage 1 training output containing .hydra/config.yaml and ckpts/best_model/pytorch_model.bin",
    )
    parser.add_argument("--scene_checkpoint", default=None)
    parser.add_argument("--scene_config", default=None)
    parser.add_argument("--skip_img_export", action="store_true")
    parser.add_argument("--img_name", default="pi3_regtokens")
    parser.add_argument(
        "--img_token_strategy",
        default="register_tokens",
        choices=["all_tokens", "register_tokens", "register_mean", "patch_mean", "all_mean"],
    )
    parser.add_argument("--img_out_dim", type=int, default=-1)
    parser.add_argument("--img_save_dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--export_camtraj", action="store_true")
    parser.add_argument("--camtraj_name", default="pi3_raw_cam_traj")
    parser.add_argument("--camtraj_save_dtype", default="float32", choices=["float16", "float32"])
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--chunk_size", type=int, default=32)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--merge_shards", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_scene_paths(args):
    output_dir = Path(args.scene_exp_dir).resolve()
    hydra_config = (
        Path(args.scene_config).resolve()
        if args.scene_config is not None
        else output_dir / ".hydra" / "config.yaml"
    )
    ckpt_path = (
        Path(args.scene_checkpoint).resolve()
        if args.scene_checkpoint is not None
        else output_dir / "ckpts" / "best_model" / "pytorch_model.bin"
    )
    return output_dir, hydra_config, ckpt_path


def build_scene_model(args, device):
    from reself.evaluation.common.modeling import model_options
    from reself.geometry.models.scene import SceneModel

    output_dir, hydra_config_path, ckpt_path = resolve_scene_paths(args)
    if not hydra_config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {hydra_config_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    options = model_options(ckpt_path, "scene", hydra_config_path)
    model = SceneModel(ckpt=str(ckpt_path), **options).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    logger.info(f"Loaded scene model from {output_dir} using checkpoint {ckpt_path}")
    return model


def load_sequence_frames(rgb_dir, image_size):
    png_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    jpg_files = sorted(glob.glob(os.path.join(rgb_dir, "*.jpg")))
    files = png_files if png_files else jpg_files
    if not files:
        return None
    images = []
    for path in files:
        image = Image.open(path).convert("RGB")
        tensor = torch.from_numpy(np.asarray(image).copy()).float().permute(2, 0, 1) / 255.0
        images.append(tensor)
    images = torch.stack(images, dim=0)
    if images.shape[-2:] != (image_size, image_size):
        images = F.interpolate(images, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return images


def select_tokens(tokens, patch_start_idx, strategy):
    if strategy == "all_tokens":
        return tokens
    if strategy == "register_tokens":
        return tokens[:, :, :patch_start_idx]
    if strategy == "register_mean":
        return tokens[:, :, :patch_start_idx].mean(dim=2)
    if strategy == "patch_mean":
        return tokens[:, :, patch_start_idx:].mean(dim=2)
    if strategy == "all_mean":
        return tokens.mean(dim=2)
    raise ValueError(f"Unknown token strategy: {strategy}")


def project_feature_dim(seq_feat, out_dim):
    if out_dim <= 0 or seq_feat.shape[-1] == out_dim:
        return seq_feat
    if seq_feat.shape[-1] > out_dim:
        return seq_feat[..., :out_dim]
    return torch.cat(
        [seq_feat, seq_feat.new_zeros(*seq_feat.shape[:-1], out_dim - seq_feat.shape[-1])], dim=-1
    )


def c2w_to_camtraj(camera_poses):
    extrinsic = torch.linalg.inv(camera_poses.float())[:, :3, :4].detach().cpu().numpy()
    ego_extri = {idx: extrinsic[idx] for idx in range(extrinsic.shape[0])}
    head_traj_dict = ego_extri_to_egoego_head_traj(ego_extri)
    head_traj = torch.from_numpy(
        np.stack([head_traj_dict[idx] for idx in range(len(head_traj_dict))], axis=0)
    ).float()
    return torch.cat(
        [matrix_to_rotation_6d(head_traj[:, :3, :3]), head_traj[:, :3, 3]], dim=1
    )


def c2w_to_pi3_root_pose(camera_poses):
    return matrix_to_pose9d(camera_poses.float())


def get_export_specs(args):
    specs = []
    if not args.skip_img_export:
        specs.append(
            {
                "name": args.img_name,
                "kind": "img",
                "token_strategy": args.img_token_strategy,
                "out_dim": args.img_out_dim,
                "save_dtype": args.img_save_dtype,
            }
        )
    if args.export_camtraj:
        specs.append(
            {"name": args.camtraj_name, "kind": "camtraj", "save_dtype": args.camtraj_save_dtype}
        )
    if not specs:
        raise ValueError("No export target enabled. Remove --skip_img_export or enable --export_camtraj.")
    return specs


def get_out_paths(args, feat_name):
    if feat_name.startswith("pi3_"):
        output_name = f"reself_{feat_name.removeprefix('pi3_')}"
    else:
        output_name = f"egoview_{feat_name}"
    base = f"{motion_data_path(args.data_dir)}/{output_name}_{args.split}"
    return f"{base}.pt", f"{base}.shard{args.shard_id:02d}of{args.num_shards:02d}.pt"


def get_amp_dtype(device):
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def get_feature_meta(feat_dict, spec, args, model, raw_img_dim):
    sample_feat = next(iter(feat_dict.values()), None)
    output_dir, hydra_config_path, ckpt_path = resolve_scene_paths(args)
    meta = {
        "feature_name": spec["name"],
        "feature_kind": spec["kind"],
        "image_size": args.image_size,
        "dim": int(sample_feat.shape[-1]) if sample_feat is not None else None,
        "split": args.split,
        "save_dtype": spec["save_dtype"],
        "source_model": "SceneModel",
        "scene_exp_dir": str(output_dir),
        "pi3_checkpoint": str(ckpt_path),
        "pi3_hydra_config": str(hydra_config_path),
    }
    if sample_feat is None:
        return meta
    meta["feature_rank"] = int(sample_feat.ndim)
    meta["frame_feature_shape"] = list(sample_feat.shape[1:]) if sample_feat.ndim >= 2 else list(sample_feat.shape)
    if spec["kind"] == "img":
        meta.update(
            {
                "token_strategy": spec["token_strategy"],
                "raw_dim": raw_img_dim,
                "out_dim": spec["out_dim"],
            }
        )
        if sample_feat.ndim == 3:
            meta.update(
                {
                    "tokens_per_frame": int(sample_feat.shape[1]),
                    "num_register_tokens": int(model.patch_start_idx),
                    "patch_tokens_per_frame": int(sample_feat.shape[1] - model.patch_start_idx),
                    "patch_grid": [args.image_size // model.patch_size, args.image_size // model.patch_size],
                }
            )
    elif spec["name"] == "pi3_camtraj":
        meta.update({"representation": "head_traj_rot6d_trans", "raw_pose_space": "metric_camera_pose_c2w"})
    else:
        meta.update(
            {
                "representation": "pi3_camera_pose_rot6d_trans",
                "raw_pose_space": "metric_camera_pose_c2w",
                "window_canonicalization": "performed_in_dataset_get_traj_feats",
            }
        )
    return meta


@torch.no_grad()
def extract_seq_outputs(frames, model, export_specs, chunk_size, device):
    outputs = {spec["name"]: [] for spec in export_specs}
    img_specs = [spec for spec in export_specs if spec["kind"] == "img"]
    camtraj_specs = [spec for spec in export_specs if spec["kind"] == "camtraj"]
    amp_dtype = get_amp_dtype(device)

    for start in range(0, len(frames), chunk_size):
        images = frames[start : start + chunk_size].unsqueeze(0).to(device)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            images = (images - model.image_mean) / model.image_std
            batch_size, frame_count, _, height, width = images.shape
            patch_h = height // model.patch_size
            patch_w = width // model.patch_size
            hidden, _, _ = model.encode(images, depths=None, intrinsics=None, with_prior=False)
            hidden, pos = model.decode(hidden, frame_count, height, width)
            hidden_tokens = hidden.reshape(batch_size, frame_count, hidden.shape[1], hidden.shape[2])
            for spec in img_specs:
                feature = select_tokens(
                    hidden_tokens, model.patch_start_idx, spec["token_strategy"]
                )[0].float().cpu()
                outputs[spec["name"]].append(project_feature_dim(feature, spec["out_dim"]))

            if camtraj_specs:
                ret_camera = model.camera_decoder(hidden, xpos=pos)
                token_count = patch_h * patch_w + model.patch_start_idx
                pos_hw = pos.reshape(batch_size, frame_count * token_count, -1)
                ret_metric = model.metric_decoder(
                    model.metric_token.repeat(batch_size, 1, 1),
                    hidden.reshape(batch_size, frame_count * token_count, -1),
                    xpos=pos_hw[:, 0:1],
                    ypos=pos_hw,
                )

        if camtraj_specs:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                camera_poses = model.camera_head(
                    ret_camera[:, model.patch_start_idx :].float(), patch_h, patch_w
                ).reshape(batch_size, frame_count, 4, 4)
                metric = model.metric_head(ret_metric.float()).reshape(batch_size).exp()
                metric_translation = camera_poses[..., :3, 3] * metric.view(batch_size, 1, 1)
                metric_camera_poses = torch.cat(
                    [
                        torch.cat(
                            [camera_poses[..., :3, :3], metric_translation.unsqueeze(-1)], dim=-1
                        ),
                        camera_poses[..., 3:, :],
                    ],
                    dim=-2,
                )
            for spec in camtraj_specs:
                converter = c2w_to_camtraj if spec["name"] == "pi3_camtraj" else c2w_to_pi3_root_pose
                outputs[spec["name"]].append(converter(metric_camera_poses[0]).cpu())

    return {name: torch.cat(chunks, dim=0) for name, chunks in outputs.items()}


def merge_shards(args, export_specs):
    for spec in export_specs:
        final_path, _ = get_out_paths(args, spec["name"])
        shard_paths = [
            f"{final_path.removesuffix('.pt')}.shard{i:02d}of{args.num_shards:02d}.pt"
            for i in range(args.num_shards)
        ]
        missing = [path for path in shard_paths if not os.path.exists(path)]
        if missing:
            raise RuntimeError(f"Missing shard files for {spec['name']}: {missing}")

        merged_feats = {}
        merged_meta = {}
        for shard_path in shard_paths:
            shard = torch.load(shard_path, map_location="cpu", weights_only=False)
            overlap = set(merged_feats).intersection(shard["feats"])
            if overlap:
                raise ValueError(f"Duplicate sequences across shards: {sorted(overlap)[:3]}")
            merged_feats.update(shard["feats"])
            merged_meta = shard.get("meta", {})
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        atomic_torch_save({"feats": merged_feats, "meta": merged_meta}, final_path)
        logger.info(f"Merged {len(shard_paths)} shards, total seqs={len(merged_feats)} -> {final_path}")


def main():
    args = parse_args()
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("shard_id must be in [0, num_shards)")
    export_specs = get_export_specs(args)
    if args.merge_shards:
        merge_shards(args, export_specs)
        return

    out_paths = {}
    existing_outputs = []
    for spec in export_specs:
        final_path, shard_path = get_out_paths(args, spec["name"])
        out_path = final_path if args.num_shards == 1 else shard_path
        out_paths[spec["name"]] = out_path
        if os.path.exists(out_path):
            existing_outputs.append(out_path)
    if existing_outputs and not args.overwrite:
        logger.info(f"Found existing outputs: {existing_outputs[:3]}. Use --overwrite to regenerate.")
        return

    split_dir = os.path.join(args.bodyscene_dir, args.split)
    seq_dirs = [path for path in sorted(glob.glob(os.path.join(split_dir, "*"))) if os.path.isdir(path)]
    if not seq_dirs:
        raise RuntimeError(f"No sequence directories found at {split_dir}")
    seq_dirs = [path for index, path in enumerate(seq_dirs) if index % args.num_shards == args.shard_id]
    logger.info(f"Shard {args.shard_id}/{args.num_shards}: {len(seq_dirs)} sequences.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_scene_model(args, device)
    dtype_map = {"float16": torch.float16, "float32": torch.float32}
    feats_by_export = {spec["name"]: {} for spec in export_specs}
    for seq_dir in tqdm(seq_dirs, desc=f"Extracting {args.split}"):
        frames = load_sequence_frames(os.path.join(seq_dir, "rgb"), args.image_size)
        if frames is None:
            continue
        seq_outputs = extract_seq_outputs(frames, model, export_specs, args.chunk_size, device)
        seq_name = os.path.basename(seq_dir)
        for spec in export_specs:
            feats_by_export[spec["name"]][seq_name] = seq_outputs[spec["name"]].to(
                dtype_map[spec["save_dtype"]]
            )

    raw_img_dim = int(2 * model.dec_embed_dim)
    for spec in export_specs:
        feat_dict = feats_by_export[spec["name"]]
        payload = {
            "feats": feat_dict,
            "meta": get_feature_meta(feat_dict, spec, args, model, raw_img_dim),
        }
        out_path = out_paths[spec["name"]]
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        atomic_torch_save(payload, out_path)
        logger.info(f"Saved {len(feat_dict)} sequences to {out_path}")


if __name__ == "__main__":
    main()
