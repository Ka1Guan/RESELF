import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_tum_line(timestamp: float, pose_c2w: np.ndarray) -> str:
    translation = pose_c2w[:3, 3]
    quat_xyzw = Rotation.from_matrix(pose_c2w[:3, :3]).as_quat()
    qx, qy, qz, qw = quat_xyzw
    return (
        f"{timestamp:.6f} "
        f"{translation[0]:.9f} {translation[1]:.9f} {translation[2]:.9f} "
        f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}"
    )


def load_pose(cam_file: Path, pose_convention: str) -> np.ndarray:
    data = np.load(cam_file)
    pose = data["pose"].astype(np.float64)
    if pose_convention == "w2c":
        pose = np.linalg.inv(pose)
    return pose


def convert_take(take_dir: Path, output_root: Path, pose_convention: str, overwrite: bool) -> bool:
    cam_dir = take_dir / "cam"
    out_file = output_root / f"{take_dir.name}.txt"

    if not cam_dir.is_dir():
        return False
    output_root.mkdir(parents=True, exist_ok=True)
    if out_file.exists() and not overwrite:
        return False

    cam_files = sorted(cam_dir.glob("*.npz"))
    if not cam_files:
        return False

    lines = []
    for cam_file in cam_files:
        pose_c2w = load_pose(cam_file, pose_convention)
        timestamp = float(cam_file.stem)
        lines.append(pose_to_tum_line(timestamp, pose_c2w))

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ee4d cam/*.npz files into TUM-format groundtruth trajectories."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to the ee4d split directory, e.g. .../val or .../train",
    )
    parser.add_argument(
        "--pose-convention",
        choices=["c2w", "w2c"],
        default="c2w",
        help="Convention used by cam/*.npz pose matrices.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing groundtruth.txt files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory to store generated TUM trajectory files. Defaults to outputs/protocol/pose_gt_<split>.",
    )
    args = parser.parse_args()

    root = args.root
    if not root.is_dir():
        raise ValueError(f"Root directory does not exist: {root}")

    if args.output_root is None:
        output_root = Path.cwd() / "outputs" / "protocol" / f"pose_gt_{root.name}"
    else:
        output_root = args.output_root

    converted = 0
    skipped = 0
    for take_dir in sorted(root.iterdir()):
        if not take_dir.is_dir():
            continue
        if convert_take(take_dir, output_root, args.pose_convention, args.overwrite):
            converted += 1
            print(f"[ok] {output_root / f'{take_dir.name}.txt'}")
        else:
            skipped += 1

    print(f"Converted {converted} takes, skipped {skipped} takes. Output root: {output_root}")


if __name__ == "__main__":
    main()
