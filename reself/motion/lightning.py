import pytorch_lightning as pl
import torch
import torch.distributed
from loguru import logger
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

from reself.motion.models.reconstruction import MotionReconstruction

from reself.motion.diffusion.factory import cfg_to_dict, create_gaussian_diffusion
from reself.motion.diffusion.resample import create_named_schedule_sampler


class MotionModule(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        if not cfg.TRAIN.ONLY_VALIDATE:
            self.save_hyperparameters(cfg_to_dict(cfg))
        self.cfg = cfg
        self.window = self.cfg.DATA.WINDOW
        self.model = MotionReconstruction(cfg)
        self.diffusion = create_gaussian_diffusion(cfg)

        self.schedule_sampler_type = "uniform"
        # self.schedule_sampler_type = "loss-second-moment"
        self.schedule_sampler = create_named_schedule_sampler(self.schedule_sampler_type, self.diffusion)
        self.last_iters = []

    def configure_optimizers(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.cfg.TRAIN.LR,
            weight_decay=self.cfg.TRAIN.WEIGHT_DECAY,
            # fused=True,
        )
        # return optimizer

        # scheduler = ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=15, verbose=True)
        scheduler = StepLR(optimizer, self.cfg.TRAIN.NUM_EPOCHS - 50, gamma=0.1)
        return [optimizer], [
            {
                "scheduler": scheduler,
                # "monitor": "val/loss_epoch",
                "interval": "epoch",
            }
        ]

    def on_train_start(self):
        if self.cfg.MODEL.CKPT_PATH is None:
            return
        if self.cfg.TRAIN.USE_CKPT_LR:
            logger.warning("Using LR from checkpoint.")
            return
        logger.warning("Discarding LR of optimizer dict and using config LR.")
        for g in self.optimizers().param_groups:
            g["lr"] = self.cfg.TRAIN.LR
        for g in self.optimizers().param_groups:
            g["weight_decay"] = self.cfg.TRAIN.WEIGHT_DECAY

    def training_step(self, batch, batch_idx, mode="train"):
        x = batch["misc"]["motion"]
        t, weights = self.schedule_sampler.sample(x.shape[0], self.device)
        losses = self.diffusion.training_losses(self.model, x, t, model_kwargs={"y": batch["y"]})
        if mode == "train" and self.schedule_sampler_type != "uniform":
            self.schedule_sampler.update_with_local_losses(t, losses["loss"].detach())

        loss = (losses["loss"] * weights).mean()

        # To monitor diffusion step wise loss
        assert losses["loss"].shape[0] == x.shape[0]
        diff_steps, bin_size = self.cfg.MODEL.DIFFUSION_STEPS, self.cfg.MODEL.DIFFUSION_STEPS // 10
        for idx, i in enumerate(range(0, diff_steps, bin_size)):
            mask = (t >= i) & (t < i + bin_size)
            if mask.any():
                range_loss = losses["loss"][mask].mean()
                self.log(
                    f"{mode}_loss/{idx}",
                    range_loss,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=mask.sum(),
                )

        for k, v in losses.items():
            self.log(f"{mode}/{k}", v.mean(), on_step=True, on_epoch=True, sync_dist=True, batch_size=x.shape[0])

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        return self.training_step(batch, batch_idx, mode="val")

    def sample(self, y, B=1, cond_scale=None, return_all_pred_xstart=False):
        for k, v in y.items():
            assert len(v) == B, f"y[{k}] has batch size {len(v)} but expected {B}"
        x = self.diffusion.p_sample_loop(
            self.model,
            (B, self.window, self.model.input_feats),
            model_kwargs={"y": y, "cond_scale": cond_scale, "diffusion": self.diffusion},
            clip_denoised=False,
            noise=None,
            progress=False,
            # skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
            # init_image=None,
            # dump_steps=None,
            # const_noise=False,
            return_all_pred_xstart=return_all_pred_xstart,
        )
        if return_all_pred_xstart:
            return x[0], x[1]  # final sample, all predicted xstart
        return x
