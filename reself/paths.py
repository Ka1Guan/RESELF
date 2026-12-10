from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = Path.cwd()
MOTION_CONFIG = PACKAGE / "motion" / "config.yaml"
OUTPUTS = ROOT / "outputs"


def motion_data_path(root):
    """Find the motion files in new datasets and previously built datasets."""
    root = Path(root)
    current = root / "ee4d_motion_uniegomotion"
    legacy = root / "uniegomotion"
    return legacy if legacy.is_dir() and not current.is_dir() else current


LEGACY_MOTION_FILES = {
    "reself_gt_raw_cam_traj_train.pt": "egoview_gt_raw_cam_traj_train.pt",
    "reself_gt_raw_cam_traj_val.pt": "egoview_gt_raw_cam_traj_val.pt",
    "reself_raw_cam_traj_train.pt": "egoview_pi3_raw_cam_traj_train.pt",
    "reself_raw_cam_traj_val.pt": "egoview_pi3_raw_cam_traj_val.pt",
    "reself_camtraj_train.pt": "egoview_pi3_camtraj_train.pt",
    "reself_camtraj_val.pt": "egoview_pi3_camtraj_val.pt",
    "reself_imgreg_train.pt": "egoview_pi3_imgreg_train.pt",
    "reself_imgreg_val.pt": "egoview_pi3_imgreg_val.pt",
    "reself_regtokens_train.pt": "egoview_pi3_regtokens_train.pt",
    "reself_regtokens_val.pt": "egoview_pi3_regtokens_val.pt",
    "reself_motion_stats_80window.pt": "pi3_localroot_beta_ee_train_stats_80window.pt",
}


def motion_file_candidates(root, filename):
    directory = motion_data_path(root)
    paths = [directory / filename]
    if filename in LEGACY_MOTION_FILES:
        paths.append(directory / LEGACY_MOTION_FILES[filename])
    return paths


def motion_file_path(root, filename):
    paths = motion_file_candidates(root, filename)
    return next((path for path in paths if path.is_file()), paths[0])


def motion_checkpoint_path(exp_dir):
    """Prefer the release checkpoint name while accepting earlier training runs."""
    exp_dir = Path(exp_dir)
    current = exp_dir / "stage2_motion.bin"
    legacy = exp_dir / "last.ckpt"
    return str(legacy if legacy.is_file() and not current.is_file() else current)


def geometry_checkpoint_path(exp_dir, release_name):
    """Use the named model file when available, including older training layouts."""
    exp_dir = Path(exp_dir)
    current = exp_dir / release_name
    legacy = exp_dir / "ckpts/best_model/pytorch_model.bin"
    return str(legacy if legacy.is_file() and not current.is_file() else current)
