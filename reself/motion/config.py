import os
from yacs.config import CfgNode as CN

_C = CN()

_C.DATA = CN()
_C.DATA.DATA_DIR = os.environ.get("EE4D_JSM_ROOT") or os.environ.get("DATA_DIR", "data/ee4d_motion")
_C.DATA.BODYSCENE_DIR = (
    os.environ.get("EE4D_JSM_ROOT") or os.environ.get("BODYSCENE_DIR", "data/ee4d_bodyscene")
)
_C.DATA.DATASET_NAME = None
_C.DATA.BATCH_SIZE = 32
_C.DATA.NUM_WORKERS = 4
_C.DATA.PIN_MEMORY = False
_C.DATA.PERSISTENT_WORKERS = False
_C.DATA.PREFETCH_FACTOR = 2
_C.DATA.WINDOW = 80  # Length of the motion sequence. At 10 fps, window of 80 is 8 seconds.
_C.DATA.REPRE_TYPE = "v4_beta"  # motion representation type, e.g. v4_beta, pi3_localroot_beta
_C.DATA.COND_IMG_FEAT = False  # whether to condition on image features
_C.DATA.COND_TRAJ = True  # whether to condition on aria trajectory
_C.DATA.TRAJ_FEAT_TYPE = None  # optional offline trajectory-like feature source, e.g. "vggt_pose", "pi3_camtraj", "pi3_raw_cam_traj", "gt_raw_cam_traj", "raw_cam_traj"
_C.DATA.STATS_FILENAME = None  # optional stats file name under the EE4D-JSM motion directory
# whether to condition on betas. We do NOT condition on betas in the paper but rather predict them.
_C.DATA.COND_BETAS = False
_C.DATA.IMG_FEAT_TYPE = "dinov2"  # image feature type if conditioning on image features, e.g. "vggt_imgreg", "pi3_imgreg", "pi3_regtokens"

_C.MODEL = CN()
_C.MODEL.CKPT_PATH = None
_C.MODEL.PREDICT_XSTART = True
_C.MODEL.DIFFUSION_STEPS = 1000
_C.MODEL.NOISE_SCHEDULE = "cosine"
_C.MODEL.MODEL_NAME = "uem"  # uem, lstm, unet
_C.MODEL.LEARN_TRAJ = False  # trajectory model for two-stage model
_C.MODEL.TRAJ_CKPT_PATH = None  # for two-stage model
_C.MODEL.MOTION_CKPT_PATH = None  # for two-stage model
_C.MODEL.ENCODER_TSFM = None  # use "add" for ablation with tsfm encoder
_C.MODEL.LSTM_TYPE = "gen"  # ["gen", "fore"]. If model is lstm, this specifies the task lstm is trained for.
_C.MODEL.FINETUNE_TYPE = None
_C.MODEL.ZERO_MASK_TOKEN = False  # whether to use zero mask token instead of a learnable one.
_C.MODEL.FREEZE_VGGT = True
_C.MODEL.TRAIN_VGGT_PROJECTOR = True
_C.MODEL.VGGT_CKPT_PATH = None
_C.MODEL.VGGT_TOKEN_STRATEGY = "camera_token"  # camera_token, register_mean, patch_mean, all_mean
_C.MODEL.VGGT_AGGREGATOR_LAYER = -1  # which aggregated VGGT layer to pool from for UEM conditioning
_C.MODEL.VGGT_OUT_DIM = 1024
_C.MODEL.PI3_OUT_DIM = 1024
_C.MODEL.PI3_NUM_REG_TOKENS = 5
_C.MODEL.PI3_REG_FUSION = "offline_mean"  # offline_mean, mlp, attnpool, mlp_2layer, attnpool_2layer
_C.MODEL.TRAJ_COND_DIM = None  # optional override for trajectory condition feature dim
_C.MODEL.VGGT_IMAGE_SIZE = 518
_C.MODEL.VGGT_BATCH_CHUNK_SIZE = 0  # 0 disables batch chunking for online VGGT.
_C.MODEL.VGGT_TEMPORAL_STRIDE = 1  # Subsample frames for online VGGT, then interpolate back to full length.
_C.MODEL.VGGT_MAX_COND_FRAMES = 0  # 0 disables the cap on online VGGT frames.
_C.MODEL.VGGT_AMP_DTYPE = "auto"  # auto, bf16, fp16

_C.TRAIN = CN()
_C.TRAIN.LR = 3.0e-5
_C.TRAIN.WEIGHT_DECAY = 0.0
_C.TRAIN.USE_CKPT_LR = False  # whether to use lr from the checkpoint rather than the config lr.
_C.TRAIN.EXP_PATH = None  # experiment log path to save logs and checkpoints
_C.TRAIN.PRECISION = "32-true"
_C.TRAIN.ACCUMULATE_GRAD_BATCHES = 1

_C.TRAIN.NUM_EPOCHS = 200
_C.TRAIN.LOG_EVERY_N_STEPS = 50
# _C.TRAIN.VAL_CHECK_INTERVAL = 1.0
_C.TRAIN.CHECK_VAL_EVERY_N_EPOCHS = 1
# _C.TRAIN.SAVE_EVERY_N_STEPS = None
_C.TRAIN.SAVE_EVERY_N_EPOCHS = 10
_C.TRAIN.ONLY_VALIDATE = False
_C.TRAIN.NUM_GPUS = 1
_C.TRAIN.DDP_FIND_UNUSED_PARAMETERS = True

_C.TRAIN.EVAL_SUFFIX = ""  # suffix to append to the evaluation and visualization results file
_C.TRAIN.EVAL_TASK = None  # task to evaluate or visualize. Should be one of ["recon", "gen", "fore"]
_C.TRAIN.EVAL_GT_FILENAME = None  # GT pkl filename under the EE4D-JSM motion directory, e.g. ee_val_gt_for_evaluation_vggt_20window.pkl. None = ee_val_gt_for_evaluation.pkl
_C.TRAIN.METRIC_PROFILE = "evo"  # legacy, pi3_camframe, evo
_C.TRAIN.COND_SCALE = None  # classifier free guidance scale. We do not use this for MotionReconstruction evaluation.
_C.TRAIN.EVAL_BATCH_SIZE = 64
_C.TRAIN.EVAL_SAMPLE_STRIDE = 10
_C.TRAIN.EVAL_MAX_SAMPLES = -1  # negative means all selected samples
_C.TRAIN.EVAL_SAMPLE_INDICES = []  # explicit dataset indices override EVAL_SAMPLE_STRIDE
_C.TRAIN.EVAL_SKIP_METRICS = False


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _C.clone()


def get_cfg():
    import sys
    import warnings

    # Example command: python train/train_uem.py CONFIG ./config/uem.yaml TRAIN.EXP_PATH ./exp/uem_v4b_dinov2 TRAIN.LR 1e-4

    warnings.filterwarnings(
        "ignore", message=".*You are using `torch.load` with `weights_only=False`.*", category=FutureWarning
    )

    cfg = get_cfg_defaults()
    argv = sys.argv.copy()

    if len(argv) > 1:
        if argv[1] == "CONFIG":
            cfg.merge_from_file(argv[2])
            argv = argv[3:]
        else:
            argv = argv[1:]
        cfg.merge_from_list(argv)
    cfg.freeze()
    print(cfg.dump())
    return cfg
