import os
import os.path as osp
import logging
import numpy as np
import torch
import hydra

from tqdm import tqdm
from omegaconf import DictConfig

from reself.evaluation.common.interfaces import infer_cameras_c2w
from reself.evaluation.common.files import filter_sequence_files, filter_sequence_list, filter_trajectory_frames, get_all_sequences, get_sequence_frame_indices, list_imgs_a_sequence, load_sequence_frame_map, load_sequence_list
from reself.evaluation.common.modeling import load_model
from reself.evaluation.common.messages import set_default_arg, write_csv, save_list_of_matrices
from reself.evaluation.pose.evo_utils import calculate_averages, load_traj, eval_metrics, plot_trajectory, get_tum_poses, save_tum_poses


@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):

    all_eval_datasets: DictConfig = hydra_cfg.eval_datasets  # see configs/evaluation/relpose-distance.yaml
    all_data_info: DictConfig     = hydra_cfg.data           # see configs/data
    model_name: str = hydra_cfg.model.model_name
    pretrained_model_name_or_path: str = hydra_cfg.model.pretrained_model_name_or_path  # see configs/evaluation/relpose-angular.yaml

    # 0. create model
    model = load_model(model_name, pretrained_model_name_or_path, hydra_cfg.device)
    logger = logging.getLogger(f"relpose-dist")
    logger.info(f"Loaded {model_name} from {pretrained_model_name_or_path}")
    selected_seq_list = load_sequence_list(hydra_cfg.sequence_selection_file)
    frame_map = load_sequence_frame_map(hydra_cfg.frame_selection_file)

    for idx_dataset, dataset_name in enumerate(all_eval_datasets, start=1):
        # 1. look up dataset config from configs/data, decide the dataset name
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        dataset_info = all_data_info[dataset_name]

        # 2. get the sequence list
        seq_list = get_all_sequences(dataset_info)
        seq_list = filter_sequence_list(seq_list, selected_seq_list)
        output_root = osp.join(hydra_cfg.output_dir, dataset_name)
        os.makedirs(output_root, exist_ok=True)

        # 3. infer for each sequence
        model = model.eval()
        logger.info(f"[{idx_dataset}/{len(all_eval_datasets)}] Infering relpose(c2w) on {dataset_name} dataset..., output to {osp.relpath(output_root, hydra_cfg.work_dir)}")

        results = []
        tbar = tqdm(seq_list, desc=f"[{dataset_name} eval]")
        for seq in tbar:
            # 4.1 list all images of this sequence
            filelist = list_imgs_a_sequence(dataset_info, seq)
            filelist = filter_sequence_files(filelist, seq, frame_map)
            filelist = filelist[:: hydra_cfg.pose_eval_stride]

            # 4.2 real inference
            # pr_poses: c2w poses, (N, 3, 4), in torch
            # pr_intrs: focals + pps, (N, 3, 3), in numpy
            pr_poses, pr_intrs = infer_cameras_c2w(filelist, model, hydra_cfg)
            pred_traj = get_tum_poses(pr_poses)

            # 4.3 save predicted poses & intrinsics
            seq_save_dir = osp.join(output_root, seq)
            os.makedirs(seq_save_dir, exist_ok=True)
            # save predicted poses
            save_tum_poses(pred_traj, osp.join(output_root, seq, "pred_traj.txt"), verbose=hydra_cfg.verbose)
            np.save(osp.join(seq_save_dir, "pred_poses.npy"), pr_poses)
            save_list_of_matrices(pr_poses.numpy().tolist(), osp.join(seq_save_dir, "pred_intrinsics.json"))
            # save predicted intrinsics (if available)
            if pr_intrs is not None:
                np.save(osp.join(seq_save_dir, "pred_intrinsics.npy"), pr_intrs)
                save_list_of_matrices(pr_intrs.tolist(), osp.join(seq_save_dir, "pred_intrinsics.json"))

            # 4.4 read ground truth trajectory
            try:
                gt_traj = load_traj(
                    gt_traj_file = dataset_info.anno.path.format(seq=seq),
                    traj_format  = dataset_info.anno.format,
                    stride       = 1,
                )
                gt_traj = filter_trajectory_frames(gt_traj, get_sequence_frame_indices(seq, frame_map))
                gt_traj = (gt_traj[0][:: hydra_cfg.pose_eval_stride], gt_traj[1][:: hydra_cfg.pose_eval_stride])
            except np.linalg.LinAlgError:
                logger.warning(f"Failed to load ground truth trajectory for sequence {seq} in dataset {dataset_name}.")
                continue

            # 4.5 evaluate predicted trajectory with ground truth trajectory, plot the trajectory
            if gt_traj is not None:
                ate, rpe_trans, rpe_rot = eval_metrics(
                    pred_traj, gt_traj,
                    seq            = seq,
                    filename       = osp.join(output_root, seq, "eval_metric.txt"),
                    alignment_mode = hydra_cfg.alignment_mode,
                    verbose        = hydra_cfg.verbose,
                )
                plot_trajectory(
                    pred_traj,
                    gt_traj,
                    title          = seq,
                    filename       = osp.join(output_root, seq, "vis.png"),
                    alignment_mode = hydra_cfg.alignment_mode,
                    verbose        = hydra_cfg.verbose,
                )
            else:
                raise ValueError(f"Ground truth trajectory not found for sequence {seq} in dataset {dataset_name}.")

            # 4.6 save sequence metrics to csv
            seq_metrics = {
                "dataset": dataset_name,
                "seq": seq,
                "alignment_mode": hydra_cfg.alignment_mode,
                "ATE": ate,
                "RPE trans": rpe_trans,
                "RPE rot": rpe_rot,
            }
            write_csv(osp.join(output_root, "seq_metrics.csv"), seq_metrics)
            results.append((seq, ate, rpe_trans, rpe_rot))

            # 4.7. update metric for a sequence to tqdm bar
            tbar.set_postfix_str(f"Seq {seq} ATE: {ate:5.2f} | RPE-trans: {rpe_trans:5.2f} | RPE-rot: {rpe_rot:5.2f}")

        avg_ate, avg_rpe_trans, avg_rpe_rot = calculate_averages(results)

        dataset_metrics = {
            "alignment_mode": hydra_cfg.alignment_mode,
            "ATE": avg_ate,
            "RPE trans": avg_rpe_trans,
            "RPE rot": avg_rpe_rot,
        }
        statistics_file = osp.join(hydra_cfg.output_dir, f"{dataset_name}-metric")  # + ".csv"
        if getattr(hydra_cfg, "save_suffix", None) is not None:
            statistics_file += f"-{hydra_cfg.save_suffix}"
        statistics_file += ".csv"
        write_csv(statistics_file, dataset_metrics)
        logger.info(f"{dataset_name} - Average pose estimation metrics: {dataset_metrics}")

    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    set_default_arg("evaluation", "relpose-distance")
    os.environ["HYDRA_FULL_ERROR"] = '1'
    # os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
    main()
