import inspect
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

from reself.geometry.models.scene import SceneModel
from reself.paths import PACKAGE

_CONFIGS = PACKAGE / "training" / "configs" / "model"


def resolve_checkpoint(path):
    path = Path(path).expanduser()
    for candidate in (path, path / "pytorch_model.bin", path / "ckpts/best_model/pytorch_model.bin"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No checkpoint found at {path}")


def model_options(checkpoint, model_name, config=None):
    if config is None:
        config = next(
            (parent / ".hydra/config.yaml" for parent in checkpoint.parents
             if (parent / ".hydra/config.yaml").is_file()),
            _CONFIGS / f"{model_name}.yaml",
        )
    model_cfg = OmegaConf.load(config).model
    # Training metadata may contain paths or targets from the original checkout.
    options = {key: model_cfg[key] for key in model_cfg
               if key not in {"_target_", "ckpt", "load_vggt"}}
    if model_name == "scene" and model_cfg.get("_target_", "").endswith(".JointModel"):
        scene_args = inspect.signature(SceneModel).parameters
        options = {key: value for key, value in options.items() if key in scene_args}
    options["use_checkpoint"] = False
    return options


def load_model(model_name, checkpoint_path, device, *, strict=False):
    checkpoint = resolve_checkpoint(checkpoint_path)
    options = model_options(checkpoint, model_name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if model_name == "scene":
        state = {key: value for key, value in state.items() if not key.startswith("uem_bridge.")}
        model = SceneModel(**options)
    elif model_name == "joint":
        from reself.geometry.models.joint import JointModel

        options["load_uem_checkpoint"] = False
        options.pop("uem_ckpt_path", None)
        if os.environ.get("MOTION_EXP_DIR"):
            options["uem_exp_path"] = os.environ["MOTION_EXP_DIR"]
        elif options.get("uem_exp_path") and not Path(options["uem_exp_path"]).is_dir():
            options["uem_exp_path"] = None
        stat_names = ("traj_mean", "traj_std", "motion_mean", "motion_std")
        # Full joint checkpoints store normalization buffers along with the weights.
        stats = {
            name: state[f"uem_bridge.{name}"]
            for name in stat_names
            if f"uem_bridge.{name}" in state
        }
        if len(stats) == len(stat_names):
            options["motion_stats"] = stats
        elif strict:
            raise ValueError(f"Expected a full Stage 3 checkpoint with motion statistics at {checkpoint}.")
        model = JointModel(**options)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    regenerated = {
        "uem_bridge.posterior_log_variance_clipped",
        "uem_bridge.posterior_mean_coef1",
        "uem_bridge.posterior_mean_coef2",
    }
    missing = [key for key in missing if key not in regenerated]
    if missing or unexpected:
        if strict:
            raise ValueError(
                f"Incompatible {model_name} checkpoint {checkpoint}. "
                f"Missing {len(missing)} keys ({missing[:5]}), "
                f"unexpected {len(unexpected)} keys ({unexpected[:5]})."
            )
        print(f"Checkpoint keys: {len(missing)} missing, {len(unexpected)} unexpected")
        print(f"Examples: {missing[:5]} / {unexpected[:5]}")
    print(f"Loaded {model_name} from {checkpoint}")
    return model.requires_grad_(False).to(device).eval()
