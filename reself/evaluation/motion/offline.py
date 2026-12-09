import copy
import sys

from reself.evaluation.motion.metrics import main as compute_3d_metrics
from reself.evaluation.motion.predictions import main as save_uem_preds


def main():

    old_argv = copy.deepcopy(sys.argv)

    from reself.motion.config import get_cfg

    cfg = get_cfg()
    assert cfg.TRAIN.EXP_PATH is not None
    assert cfg.MODEL.CKPT_PATH is not None or cfg.MODEL.TRAJ_CKPT_PATH is not None

    # When MODEL.FINETUNE_TYPE is set (e.g. recon), only evaluate that task.
    # Otherwise evaluate all three tasks.
    if cfg.MODEL.FINETUNE_TYPE is not None and cfg.MODEL.FINETUNE_TYPE in ["recon", "gen", "fore"]:
        tasks = [cfg.MODEL.FINETUNE_TYPE]
    else:
        tasks = ["recon", "gen", "fore"]

    try:
        for task in tasks:
            sys.argv = old_argv + ["TRAIN.EVAL_TASK", task]
            save_uem_preds()

            if not cfg.TRAIN.EVAL_SKIP_METRICS:
                compute_3d_metrics(
                    cfg.TRAIN.EXP_PATH,
                    task,
                    cfg.TRAIN.EVAL_SUFFIX or "",
                    cfg.DATA.DATA_DIR,
                    cfg.TRAIN.EVAL_GT_FILENAME or "ee_val_gt_for_evaluation.pkl",
                    cfg.TRAIN.METRIC_PROFILE,
                )
    finally:
        sys.argv = old_argv

if __name__ == "__main__":
    main()
