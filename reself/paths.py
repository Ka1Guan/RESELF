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
