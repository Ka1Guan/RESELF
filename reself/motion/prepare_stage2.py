"""Prepare the EE4D-JSM motion inputs used by Stage 2 training and evaluation."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from reself.paths import motion_data_path


ROOT = Path(__file__).resolve().parents[2]
SCENE_CONFIG = ROOT / "reself/training/configs/model/scene.yaml"
MOTION_CONFIG = ROOT / "reself/motion/config.yaml"
STATS_FILENAME = "pi3_localroot_beta_ee_train_stats_80window.pt"
TRAJECTORY_SUFFIX = "val_fullseq_max1000_rows"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/EE4D-JSM")
    parser.add_argument("--scene-exp-dir", type=Path, default=ROOT / "outputs/stage1")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs for optional sharded export, e.g. 0,1")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing Stage 2 inputs")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.scene_exp_dir = args.scene_exp_dir.resolve()
    args.gpus = [gpu.strip() for gpu in args.gpus.split(",")]
    if not args.gpus or any(not gpu.isdigit() for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus must contain distinct, comma-separated GPU IDs")
    return args


def run(command, env):
    print("Running:", " ".join(str(arg) for arg in command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def export_tokens(args, env, split, motion_dir):
    output = motion_dir / f"egoview_pi3_regtokens_{split}.pt"
    if output.is_file() and not args.overwrite:
        print(f"Keeping {output}", flush=True)
        return

    common = [
        sys.executable, "-m", "reself.motion.export_features",
        "--split", split,
        "--data_dir", str(args.data_root),
        "--bodyscene_dir", str(args.data_root),
        "--scene_exp_dir", str(args.scene_exp_dir),
        "--scene_config", str(SCENE_CONFIG),
    ]
    if len(args.gpus) == 1:
        if args.overwrite:
            common.append("--overwrite")
        run(common, dict(env, CUDA_VISIBLE_DEVICES=args.gpus[0]))
        return

    workers = []
    log_dir = ROOT / "outputs/stage2/feature_export"
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        for shard_id, gpu_id in enumerate(args.gpus):
            command = [*common, "--num_shards", str(len(args.gpus)), "--shard_id", str(shard_id), "--overwrite"]
            log_path = log_dir / f"{split}_shard{shard_id:02d}.log"
            log = log_path.open("w", encoding="utf-8")
            try:
                worker = subprocess.Popen(command, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=gpu_id),
                                          stdout=log, stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            workers.append((worker, log, log_path))
            print(f"Exporting {split} shard {shard_id + 1}/{len(args.gpus)} on GPU {gpu_id}, log {log_path}", flush=True)
    finally:
        failures = []
        for worker, log, log_path in workers:
            code = worker.wait()
            log.close()
            if code:
                failures.append(str(log_path))
    if failures:
        raise RuntimeError(f"Feature export failed; inspect: {', '.join(failures)}")

    run([*common, "--num_shards", str(len(args.gpus)), "--shard_id", "0", "--merge_shards"], env)
    for shard_id in range(len(args.gpus)):
        (motion_dir / f"egoview_pi3_regtokens_{split}.shard{shard_id:02d}of{len(args.gpus):02d}.pt").unlink()


def export_val_trajectory(args, env, motion_dir):
    target = motion_dir / "egoview_pi3_raw_cam_traj_val.pt"
    if target.is_file() and not args.overwrite:
        print(f"Keeping {target}", flush=True)
        return

    output_dir = ROOT / "outputs/evaluation/stage1/trajectory"
    source = output_dir / f"ee4d-pi3_camframe_rootpose-{TRAJECTORY_SUFFIX}.pt"
    command = [
        sys.executable, "-m", "reself.evaluation.pose.export",
        "evaluation=export-trajectory",
        f"work_dir={ROOT}",
        f"output_dir={output_dir}",
        f"model.pretrained_model_name_or_path={args.scene_exp_dir / 'ckpts/best_model/pytorch_model.bin'}",
        f"save_suffix={TRAJECTORY_SUFFIX}",
        "overwrite=true",
    ]
    if len(args.gpus) > 1:
        command.append(f"gpu_ids={list(range(len(args.gpus)))}")
    run(command, dict(env, CUDA_VISIBLE_DEVICES=",".join(args.gpus)))

    if not source.is_file():
        raise FileNotFoundError(f"Expected Stage 1 trajectory export: {source}")
    temporary = target.with_suffix(".partial")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    args = parse_args()
    motion_dir = motion_data_path(args.data_root)
    for required in (
        args.data_root / "train", args.data_root / "val",
        motion_dir / "ee_train.pt", motion_dir / "ee_val.pt",
        args.scene_exp_dir / "ckpts/best_model/pytorch_model.bin", SCENE_CONFIG, MOTION_CONFIG,
        Path(os.environ.get("SMPL_ROOT", ROOT / "assets")) / "smplx/SMPLX_NEUTRAL.npz",
    ):
        if not required.exists():
            raise FileNotFoundError(f"Stage 2 input missing: {required}")

    env = os.environ.copy()
    env["EE4D_JSM_ROOT"] = str(args.data_root)
    env.setdefault("SMPL_ROOT", str(ROOT / "assets"))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    motion_dir.mkdir(parents=True, exist_ok=True)

    train_trajectory = motion_dir / "egoview_gt_raw_cam_traj_train.pt"
    if args.overwrite or not train_trajectory.is_file():
        command = [
            sys.executable, "-m", "reself.motion.export_gt_trajectory",
            "--split", "train", "--motion_data_dir", str(args.data_root),
            "--source_data_dir", str(args.data_root), "--out_path", str(train_trajectory),
        ]
        if args.overwrite:
            command.append("--overwrite")
        run(command, env)

    for split in ("train", "val"):
        export_tokens(args, env, split, motion_dir)
    export_val_trajectory(args, env, motion_dir)

    stats = motion_dir / STATS_FILENAME
    if args.overwrite or not stats.is_file():
        command = [sys.executable, "-m", "reself.motion.save_stats", "CONFIG", str(MOTION_CONFIG)]
        if args.overwrite:
            command.insert(3, "--overwrite")
        run(command, env)

    required_files = (
        "ee_train.pt", "ee_val.pt", "egoview_gt_raw_cam_traj_train.pt",
        "egoview_pi3_raw_cam_traj_val.pt", "egoview_pi3_regtokens_train.pt",
        "egoview_pi3_regtokens_val.pt", STATS_FILENAME,
    )
    missing = [str(motion_dir / name) for name in required_files if not (motion_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Stage 2 outputs missing: {', '.join(missing)}")
    print(f"Stage 2 inputs ready in {motion_dir} ({len(required_files)} files)", flush=True)


if __name__ == "__main__":
    main()
