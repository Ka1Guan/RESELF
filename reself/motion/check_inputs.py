import argparse
import os
from pathlib import Path


from reself.paths import motion_checkpoint_path, motion_data_path
EXP_NAME = "stage2"


def format_size(size):
    value = float(size)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if value < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0


def parser():
    project_root = Path.cwd()
    data_dir = os.environ.get("UEM_DATA_ROOT")
    bodyscene_dir = os.environ.get("EE4D_BODYSCENE_ROOT")
    smpl_root = os.environ.get(
        "UEM_SMPL_ROOT", str(project_root / "third_party" / "MotionReconstruction" / "pretrained")
    )
    arg_parser = argparse.ArgumentParser(description="Check Stage 2 training and evaluation inputs.")
    arg_parser.add_argument("--mode", choices=["train", "test", "all"], default="all")
    arg_parser.add_argument(
        "--data_dir", default=data_dir, required=data_dir is None
    )
    arg_parser.add_argument(
        "--bodyscene_dir", default=bodyscene_dir, required=bodyscene_dir is None
    )
    arg_parser.add_argument(
        "--scene_exp_dir",
        default=os.environ.get(
            "PI3_EGO_EXP_DIR",
            str(project_root / "outputs" / "stage1"),
        ),
        help="Stage 1 output used to create the offline motion conditions.",
    )
    arg_parser.add_argument("--scene_checkpoint", default=None)
    arg_parser.add_argument("--scene_config", default=None)
    arg_parser.add_argument("--trajectory_checkpoint", default=None)
    arg_parser.add_argument(
        "--motion_checkpoint",
        default=os.environ.get(
            "UEM_CKPT",
            motion_checkpoint_path(project_root / "outputs" / EXP_NAME),
        ),
    )
    arg_parser.add_argument("--smpl_root", default=smpl_root)
    return arg_parser


def dependency_rows(args):
    uem_dir = motion_data_path(args.data_dir)
    scene_exp_dir = Path(args.scene_exp_dir)
    scene_checkpoint = (
        Path(args.scene_checkpoint)
        if args.scene_checkpoint
        else scene_exp_dir / "ckpts" / "best_model" / "pytorch_model.bin"
    )
    scene_config = (
        Path(args.scene_config)
        if args.scene_config
        else scene_exp_dir / ".hydra" / "config.yaml"
    )
    trajectory_checkpoint = (
        Path(args.trajectory_checkpoint)
        if args.trajectory_checkpoint
        else scene_checkpoint
    )
    common = [
        (
            "SMPL-X neutral body",
            Path(args.smpl_root) / "smplx" / "SMPLX_NEUTRAL.npz",
            "external licensed asset",
        ),
        (
            "normalization stats",
            uem_dir / "pi3_localroot_beta_ee_train_stats_80window.pt",
            "reself.motion.save_stats",
        ),
    ]
    train = [
        ("train motion", uem_dir / "ee_train.pt", "reself.motion.prepare_data"),
        ("validation motion", uem_dir / "ee_val.pt", "reself.motion.prepare_data"),
        ("train scene register tokens", uem_dir / "egoview_pi3_regtokens_train.pt", "reself.motion.export_features"),
        ("validation scene register tokens", uem_dir / "egoview_pi3_regtokens_val.pt", "reself.motion.export_features"),
        (
            "train GT raw camera trajectory",
            uem_dir / "egoview_gt_raw_cam_traj_train.pt",
            "reself.motion.export_gt_trajectory",
        ),
        (
            "validation predicted camera trajectory",
            uem_dir / "egoview_pi3_raw_cam_traj_val.pt",
            "reself.evaluation.pose.export",
        ),
    ]
    test = [
        ("validation motion", uem_dir / "ee_val.pt", "reself.motion.prepare_data"),
        ("validation scene register tokens", uem_dir / "egoview_pi3_regtokens_val.pt", "reself.motion.export_features"),
        (
            "validation predicted camera trajectory",
            uem_dir / "egoview_pi3_raw_cam_traj_val.pt",
            "reself.evaluation.pose.export",
        ),
        (
            "evaluation GT",
            uem_dir / "ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_80window.pkl",
            "reself.evaluation.motion.prepare_offline_gt",
        ),
        ("Motion checkpoint", Path(args.motion_checkpoint), "reself.training.train_motion"),
    ]
    upstream = [
        ("raw EE4D-Motion directory", Path(args.data_dir) / "ee4d_motion", "raw ee4d_motion.zip"),
        (
            "EgoExo4D take metadata",
            Path(args.data_dir) / "takes.json",
            "raw/processed EE4D-Motion package",
        ),
        (
            "EE4D split metadata",
            Path(args.data_dir) / "annotations" / "splits.json",
            "raw/processed EE4D-Motion package",
        ),
        ("BodyScene train", Path(args.bodyscene_dir) / "train", "source RGB and camera/info_*.json"),
        ("BodyScene val", Path(args.bodyscene_dir) / "val", "source RGB and camera/info_*.json"),
        (
            "Scene model config for register tokens",
            scene_config,
            "Stage 1 training output",
        ),
        (
            "Scene checkpoint for register tokens",
            scene_checkpoint,
            "Stage 1 training output",
        ),
        (
            "Scene checkpoint for validation trajectory",
            trajectory_checkpoint,
            "Stage 1 training output",
        ),
    ]
    selected = common
    if args.mode in ["train", "all"]:
        selected += train
    if args.mode in ["test", "all"]:
        selected += test
    return selected, upstream


def print_rows(title, rows):
    print(f"\n{title}")
    missing = []
    seen = set()
    for label, path, generator in rows:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        exists = path.exists()
        size = format_size(path.stat().st_size) if exists and path.is_file() else "directory" if exists else "-"
        print(f"[{'OK' if exists else 'MISSING'}] {label}: {path} ({size})")
        print(f"    source: {generator}")
        if not exists:
            missing.append(path)
    return missing


def main():
    args = parser().parse_args()
    direct, upstream = dependency_rows(args)
    missing = print_rows("Direct train/test dependencies", direct)
    print_rows("Inputs required only when regenerating derived files", upstream)
    if missing:
        raise SystemExit(f"Missing {len(missing)} direct dependencies")
    print("\nAll direct dependencies for the selected mode exist.")


if __name__ == "__main__":
    main()
