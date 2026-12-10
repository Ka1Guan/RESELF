"""Run joint scene and body reconstruction on an egocentric video."""

import argparse
import math
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
import torch

from reself.evaluation.common.interfaces import _inference_autocast
from reself.evaluation.common.modeling import load_model
from reself.motion.datasets.feats import PI3_CAMERA_TO_UEM_HEAD_ROT
from reself.motion.datasets.representation_utils import repre_to_full_sequence
from reself.motion.datasets.smpl_utils import evaluate_smpl, get_smpl


def _read_video(path: Path, *, start: int, stride: int | None, limit: int, width: int):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video {path}.")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 10.0
        stride = stride or max(1, round(source_fps / 10.0))
        if start and not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Could not seek to frame {start} in {path}.")

        while len(frames) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            if not frames:
                height = max(1, round(frame.shape[0] * width / frame.shape[1] / 14)) * 14
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)
            frames.append(np.asarray(resized))
            if len(frames) == limit or not all(capture.grab() for _ in range(stride - 1)):
                break
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No video frames decoded from frame {start} in {path}.")
    frame_indices = list(range(start, start + stride * len(frames), stride))
    return np.stack(frames), frame_indices, source_fps / stride


def _sample_scene_points(
    points: torch.Tensor,
    conf: torch.Tensor,
    colors: np.ndarray,
    max_points: int,
    conf_quantile: float,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    num_frames = int(points.shape[0])
    per_frame = max(1, int(np.ceil(max_points / max(num_frames, 1))))
    selected_points = []
    selected_colors = []
    for frame_idx in range(num_frames):
        frame_points = points[frame_idx].detach().float().cpu().reshape(-1, 3).numpy()
        frame_conf = conf[frame_idx].detach().float().cpu().reshape(-1).numpy()
        frame_colors = colors[frame_idx].reshape(-1, 3)

        finite = np.isfinite(frame_points).all(axis=1) & np.isfinite(frame_conf)
        candidate_idx = np.flatnonzero(finite)
        if candidate_idx.size == 0:
            continue
        candidate_conf = frame_conf[candidate_idx]
        if 0.0 < conf_quantile < 1.0:
            threshold = np.quantile(candidate_conf, conf_quantile)
            quantile_idx = candidate_idx[candidate_conf >= threshold]
            if quantile_idx.size:
                candidate_idx = quantile_idx
                candidate_conf = frame_conf[candidate_idx]
        if candidate_idx.size > per_frame:
            top_idx = np.argpartition(candidate_conf, -per_frame)[-per_frame:]
            candidate_idx = candidate_idx[top_idx]

        selected_points.append(frame_points[candidate_idx].astype(np.float32, copy=False))
        selected_colors.append(frame_colors[candidate_idx])

    if not selected_points:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    sampled_points = np.concatenate(selected_points, axis=0)[:max_points]
    sampled_colors = np.concatenate(selected_colors, axis=0)[:max_points]
    return sampled_points, sampled_colors


def _sample_scene_frames(
    points: torch.Tensor, conf: torch.Tensor, colors: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep one confident pixel per 2x2 cell for each video frame."""
    sampled_frames = []
    for frame_idx in range(len(points)):
        frame_points = points[frame_idx].detach().float().cpu().numpy()
        frame_conf = conf[frame_idx].detach().float().cpu().numpy()
        height, width = frame_conf.shape
        height -= height % 2
        width -= width % 2
        frame_points = frame_points[:height, :width]
        frame_conf = frame_conf[:height, :width]
        frame_colors = colors[frame_idx, :height, :width]

        valid = np.isfinite(frame_points).all(axis=-1) & np.isfinite(frame_conf)
        scores = np.where(valid, frame_conf, -np.inf)
        cell_scores = np.stack(
            (scores[::2, ::2], scores[::2, 1::2],
             scores[1::2, ::2], scores[1::2, 1::2]),
            axis=-1,
        )
        choice = cell_scores.argmax(axis=-1)
        rows, cols = np.indices(choice.shape)
        selected_rows = rows * 2 + choice // 2
        selected_cols = cols * 2 + choice % 2
        selected_valid = np.isfinite(cell_scores.max(axis=-1))
        selected_scores = cell_scores.max(axis=-1)[selected_valid]
        ranking = np.argsort(selected_scores)[::-1]
        sampled_frames.append((
            np.ascontiguousarray(frame_points[selected_rows, selected_cols][selected_valid][ranking], dtype=np.float32),
            np.ascontiguousarray(frame_colors[selected_rows, selected_cols][selected_valid][ranking], dtype=np.uint8),
        ))
    return sampled_frames


def _resolve_checkpoint(checkpoint: str | Path) -> Path:
    location = str(checkpoint)
    if location.startswith("hf://"):
        parts = location.removeprefix("hf://").split("/", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError("Hugging Face checkpoints use hf://<owner>/<repo>/<filename>.")
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=f"{parts[0]}/{parts[1]}", filename=parts[2]))
    return Path(location).expanduser()


@torch.inference_mode()
def _predict_video(args) -> dict:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {args.device}")

    smpl = get_smpl(smpl_root=args.smpl_root)
    print(f"Loading Stage 3 checkpoint {args.checkpoint}", flush=True)
    model = load_model("joint", _resolve_checkpoint(args.checkpoint), args.device, strict=True)
    window = model.uem_bridge.window
    limit = window if args.num_frames is None else args.num_frames
    if limit > window:
        raise ValueError(f"This checkpoint accepts at most {window} frames per clip.")

    frames, frame_indices, fps = _read_video(
        args.video,
        start=args.start_frame,
        stride=args.frame_stride,
        limit=limit,
        width=args.image_width,
    )
    # Match the RGB-file pipeline: normalize contiguous CHW tensors on CPU
    # before transferring to the GPU. Tiny rounding changes affect BF16 inference.
    imgs = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    imgs = imgs.to(dtype=torch.float32).div_(255.0).unsqueeze(0).to(args.device)
    print(
        f"Predicting scene and motion from {len(frames)} frames "
        f"({frames.shape[2]}x{frames.shape[1]}, {fps:.2f} fps)",
        flush=True,
    )
    torch.manual_seed(args.seed)
    with _inference_autocast(args.device):
        pred = model.sample_uem_motion(imgs, return_pi3_outputs=True)

    motion_norm = pred["motion"][0, :len(frames)].cpu().float()
    mean = model.uem_bridge.motion_mean.cpu().float()
    std = model.uem_bridge.motion_std.cpu().float()
    motion = motion_norm * (std + 1e-6) + mean
    traj_repre = pred["traj"][0, :len(frames)].cpu().float()
    head_poses, smpl_params, _ = repre_to_full_sequence(
        "pi3_localroot_beta", motion, traj_repre, smpl, None, None
    )
    _, vertices, _ = evaluate_smpl(smpl, smpl_params, max_parallel_smpl_evals=window)

    camera_poses = pred["camera_poses"][0].cpu().float()
    motion_rotation = camera_poses[0, :3, :3] @ PI3_CAMERA_TO_UEM_HEAD_ROT
    translation = camera_poses[0, :3, 3]
    head_poses = head_poses.float()
    head_poses[:, :3, :3] = motion_rotation[None] @ head_poses[:, :3, :3]
    head_poses[:, :3, 3] = (motion_rotation @ head_poses[:, :3, 3].T).T + translation
    vertices = (motion_rotation @ vertices.float().transpose(1, 2)).transpose(1, 2) + translation
    scene = pred["pi3_outputs"]
    pointcloud, pointcloud_colors = _sample_scene_points(
        scene["points"][0], scene["conf"][0, ..., 0], frames,
        max_points=args.max_points, conf_quantile=args.conf_quantile,
    )
    scene_frames = _sample_scene_frames(
        scene["points"][0], scene["conf"][0, ..., 0], frames
    )
    return {
        "seq_name": args.video.name,
        "frame_indices": frame_indices,
        "fps": fps,
        "rgb_frames": frames,
        "motion_repre": motion.numpy(),
        "traj_raw": head_poses.numpy(),
        "verts_raw": vertices.numpy(),
        "faces": np.asarray(smpl.faces, dtype=np.int32),
        "camera_T": camera_poses.numpy(),
        "pointcloud": pointcloud,
        "pointcloud_colors": pointcloud_colors,
        "scene_frames": scene_frames,
        "scene_confidence_sorted": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict and view 3D scene geometry and body motion from an egocentric video."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Local video file")
    source.add_argument(
        "--prediction-path", "--prediction_path", type=Path,
        help="Open a previously saved prediction",
    )
    parser.add_argument(
        "--checkpoint", "--model_path",
        default=os.environ.get("STAGE3_CKPT", "hf://KaiGuan/RESELF/stage3_joint.bin"),
        help="Local checkpoint or hf://<owner>/<repo>/<filename> (default: RESELF Stage 3 from Hugging Face)",
    )
    parser.add_argument("--smpl-root", type=Path, help="Directory containing smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based frame index in the video")
    parser.add_argument("--frame-stride", type=int, help="Sample every N frames (default: near 10 fps)")
    parser.add_argument("--num-frames", type=int, help="Maximum sampled frames (default: checkpoint window)")
    parser.add_argument("--image-width", type=int, default=448, help="Inference width, a multiple of 14")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--conf-quantile", type=float, default=0.75)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument("--fps", type=float, help="Override playback speed")
    parser.add_argument("--output", type=Path, help="Optional prediction file (.pkl)")
    parser.add_argument("--web-dir", type=Path, help="Directory for generated WebGL demos (default: outputs/demo)")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", help="Predict without starting the viewer")
    args = parser.parse_args()

    if args.start_frame < 0 or any(
        value is not None and value < 1 for value in (args.frame_stride, args.num_frames)
    ):
        parser.error("--start-frame must be nonnegative and frame stride/count must be positive")
    if args.image_width <= 0 or args.image_width % 14:
        parser.error("--image-width must be a positive multiple of 14")
    if args.max_points < 0 or not 0 <= args.conf_quantile < 1:
        parser.error("--max-points must be nonnegative and --conf-quantile must be in [0, 1)")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive")

    if args.prediction_path:
        result = joblib.load(args.prediction_path.expanduser())
    else:
        args.video = args.video.expanduser()
        if not args.video.is_file():
            parser.error(f"Video file does not exist: {args.video}")
        if args.smpl_root:
            args.smpl_root = args.smpl_root.expanduser()
        result = _predict_video(args)

    if args.output:
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, output, compress=3)
        print(f"Saved prediction to {output}", flush=True)

    scene_point_count = (
        sum(len(points) for points, _ in result["scene_frames"])
        if "scene_frames" in result else len(result["pointcloud"])
    )
    print(
        f"Predicted {len(result['verts_raw'])} body meshes, {len(result['camera_T'])} camera poses, "
        f"and {scene_point_count} scene points.",
        flush=True,
    )
    if args.dry_run:
        return

    from reself.visualization.webgl import export_demo, serve_demo

    directory = export_demo(result, fps=args.fps, web_dir=args.web_dir)
    print(f"Exported interactive demo to {directory}", flush=True)
    try:
        serve_demo(directory, args.host, args.port)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
