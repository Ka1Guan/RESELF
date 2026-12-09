import argparse
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from reself.motion.config import get_cfg
from reself.motion.datasets.ee4d_motion_dataset import EE4D_Motion_DataModule
from reself.motion.ema import EMA
from reself.motion.lightning import MotionModule
from reself.paths import motion_checkpoint_path


class MotionCheckpoint(pl.callbacks.ModelCheckpoint):
    FILE_EXTENSION = ".bin"
    CHECKPOINT_NAME_LAST = "stage2_motion"


def _batch_limit(value: str):
    value = value.strip()
    return float(value) if "." in value else int(value)


def _parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Train or validate the motion reconstruction model.",
        epilog=(
            "YACS arguments follow the runtime flags, for example: "
            "CONFIG path/to/motion.yaml TRAIN.EXP_PATH path/to/output"
        ),
    )
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Instantiate the configured model and load MODEL.CKPT_PATH, then exit without loading datasets.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one train batch and one validation batch without writing logs or checkpoints.",
    )
    parser.add_argument("--limit-train-batches", type=_batch_limit, default=None)
    parser.add_argument("--limit-val-batches", type=_batch_limit, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--num-sanity-val-steps", type=int, default=None)
    parser.add_argument("--accelerator", choices=["cpu", "gpu", "auto"], default="gpu")
    runtime_args, cfg_args = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *cfg_args]
        cfg = get_cfg()
    finally:
        sys.argv = old_argv
    return runtime_args, cfg


def _resolve_checkpoint(cfg):
    ckpt_path = cfg.MODEL.CKPT_PATH
    if ckpt_path == "last_ckpt":
        ckpt_path = motion_checkpoint_path(cfg.TRAIN.EXP_PATH)
    if ckpt_path is not None:
        ckpt_path = str(Path(ckpt_path).expanduser().resolve())
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint does not exist: {ckpt_path}")
    return ckpt_path


def _load_only(cfg, ckpt_path):
    if ckpt_path is None:
        model = MotionModule(cfg)
        source = "random initialization"
    else:
        model = MotionModule.load_from_checkpoint(ckpt_path, cfg=cfg, map_location="cpu")
        source = ckpt_path
    num_params = sum(parameter.numel() for parameter in model.parameters())
    num_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Loaded motion model from {source}")
    print(f"parameters={num_params} trainable_parameters={num_trainable}")


def _make_logger(exp_path):
    try:
        return TensorBoardLogger(
            exp_path,
            name="",
            version="",
            default_hp_metric=False,
            flush_secs=60,
        )
    except ModuleNotFoundError:
        print("TensorBoard is unavailable; falling back to CSV logs.")
        return CSVLogger(exp_path, name="", version="")


def main():
    runtime_args, cfg = _parse_runtime_args()
    if cfg.TRAIN.EXP_PATH is None:
        raise ValueError("TRAIN.EXP_PATH must be set")

    pl.seed_everything(62, workers=True)
    ckpt_path = _resolve_checkpoint(cfg)
    if runtime_args.load_only:
        _load_only(cfg, ckpt_path)
        return

    smoke_test = runtime_args.smoke_test
    os.makedirs(cfg.TRAIN.EXP_PATH, exist_ok=True)

    datamodule = EE4D_Motion_DataModule(cfg)
    model = MotionModule(cfg)

    logger = False
    if not smoke_test:
        logger = _make_logger(cfg.TRAIN.EXP_PATH)

    callbacks = [TQDMProgressBar(refresh_rate=1), EMA(0.999)]
    if not smoke_test:
        callbacks.insert(
            0,
            MotionCheckpoint(
                dirpath=cfg.TRAIN.EXP_PATH,
                every_n_epochs=cfg.TRAIN.SAVE_EVERY_N_EPOCHS,
                save_top_k=-1,
                save_last=True,
                enable_version_counter=False,
            ),
        )
        callbacks.insert(1, LearningRateMonitor("step"))

    strategy = "auto"
    if cfg.TRAIN.NUM_GPUS > 1:
        strategy = DDPStrategy(find_unused_parameters=cfg.TRAIN.DDP_FIND_UNUSED_PARAMETERS)

    limit_train_batches = runtime_args.limit_train_batches
    limit_val_batches = runtime_args.limit_val_batches
    max_epochs = runtime_args.max_epochs
    num_sanity_val_steps = runtime_args.num_sanity_val_steps
    if smoke_test:
        limit_train_batches = 1
        limit_val_batches = 1
        max_epochs = 1
        num_sanity_val_steps = 0

    trainer_kwargs = {}
    if limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = limit_train_batches
    if limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = limit_val_batches

    trainer = pl.Trainer(
        default_root_dir=cfg.TRAIN.EXP_PATH,
        logger=logger,
        devices=cfg.TRAIN.NUM_GPUS,
        accelerator=runtime_args.accelerator,
        strategy=strategy,
        precision=cfg.TRAIN.PRECISION,
        num_sanity_val_steps=2 if num_sanity_val_steps is None else num_sanity_val_steps,
        log_every_n_steps=cfg.TRAIN.LOG_EVERY_N_STEPS,
        callbacks=callbacks,
        max_epochs=cfg.TRAIN.NUM_EPOCHS if max_epochs is None else max_epochs,
        check_val_every_n_epoch=cfg.TRAIN.CHECK_VAL_EVERY_N_EPOCHS,
        gradient_clip_algorithm="norm",
        gradient_clip_val=1.0,
        accumulate_grad_batches=cfg.TRAIN.ACCUMULATE_GRAD_BATCHES,
        enable_checkpointing=not smoke_test,
        **trainer_kwargs,
    )

    if ckpt_path is not None and ckpt_path.startswith(str(Path(cfg.TRAIN.EXP_PATH).resolve())):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        trainer.fit_loop.epoch_loop._batches_that_stepped = checkpoint["global_step"]
        del checkpoint

    if cfg.TRAIN.ONLY_VALIDATE:
        trainer.validate(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        return

    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
