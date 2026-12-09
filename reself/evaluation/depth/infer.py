import hydra
import os
import os.path as osp
import glob
import logging
import multiprocessing as mp
import torch
import json
from omegaconf import DictConfig, ListConfig, OmegaConf

from reself.evaluation.common.interfaces import infer_videodepth
from reself.evaluation.common.files import filter_sequence_files, filter_sequence_list, get_all_sequences, load_sequence_frame_map, load_sequence_list
from reself.evaluation.common.modeling import load_model
from reself.evaluation.common.messages import set_default_arg
from reself.evaluation.depth.utils import save_depth_maps


def _is_sequence_complete(save_dir: str, expected_frames: int):
    if not osp.isdir(save_dir):
        return False

    depth_count = len(glob.glob(osp.join(save_dir, "*.npy")))
    vis_count = len(glob.glob(osp.join(save_dir, "*.png")))
    has_time = osp.isfile(osp.join(save_dir, "_time.json"))
    has_frames = osp.isfile(osp.join(save_dir, "_frames.txt"))
    return depth_count == expected_frames and vis_count == expected_frames and has_time and has_frames


def _list_imgs_from_resolved_cfg(dataset_info: dict, seq: str, frame_map=None):
    filelist = sorted(glob.glob(f"{dataset_info['img']['path'].format(seq=seq)}/*.{dataset_info['img']['ext']}"))
    return filter_sequence_files(filelist, seq, frame_map)


def _split_sequences(seq_list, num_chunks):
    chunks = [[] for _ in range(num_chunks)]
    for idx, seq in enumerate(seq_list):
        chunks[idx % num_chunks].append(seq)
    return [chunk for chunk in chunks if chunk]


def _process_sequences(seq_list, dataset_name, dataset_info, run_cfg, device, worker_name):
    model = load_model(run_cfg["model_name"], run_cfg["pretrained_model_name_or_path"], device)
    output_root = osp.join(run_cfg["output_dir"], dataset_name)
    os.makedirs(output_root, exist_ok=True)
    frame_map = load_sequence_frame_map(run_cfg["frame_selection_file"])
    print(f"[{worker_name}] Loaded {run_cfg['model_name']} on {device}, {len(seq_list)} sequences.")

    worker_cfg = OmegaConf.create({
        "device": device,
        "load_img_size": run_cfg["load_img_size"],
        "verbose": run_cfg["verbose"],
        "overwrite": run_cfg["overwrite"],
    })

    for seq_idx, seq in enumerate(seq_list, start=1):
        filelist = _list_imgs_from_resolved_cfg(dataset_info, seq, frame_map)
        save_dir = osp.join(output_root, seq)

        if not run_cfg["overwrite"] and _is_sequence_complete(save_dir, len(filelist)):
            print(f"[{worker_name}] [{seq_idx}/{len(seq_list)}] Skip {seq}")
            continue

        time_used, depth_maps, conf_self = infer_videodepth(filelist, model, worker_cfg)
        print(f"[{worker_name}] [{seq_idx}/{len(seq_list)}] Done {seq}, time: {time_used}")

        os.makedirs(save_dir, exist_ok=True)
        save_depth_maps(depth_maps, save_dir, conf_self=conf_self)
        with open(osp.join(save_dir, "_time.json"), "w", encoding="utf-8") as f:
            json.dump({
                "time": time_used,
                "frames": len(filelist),
            }, f, indent=4)
        with open(osp.join(save_dir, "_frames.txt"), "w", encoding="utf-8") as f:
            for path in filelist:
                f.write(f"{osp.basename(path)}\n")

    del model
    torch.cuda.empty_cache()


def _worker_main(worker_idx, gpu_id, seq_list, dataset_name, dataset_info, run_cfg):
    device = f"cuda:{gpu_id}"
    worker_name = f"{dataset_name}-gpu{gpu_id}"
    _process_sequences(seq_list, dataset_name, dataset_info, run_cfg, device, worker_name)


@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):
    all_eval_datasets: ListConfig      = hydra_cfg.eval_datasets  # see configs/evaluation/videodepth.yaml
    all_data_info: DictConfig          = hydra_cfg.data           # see configs/data/depth.yaml
    model_name: str = hydra_cfg.model.model_name
    pretrained_model_name_or_path: str = hydra_cfg.model.pretrained_model_name_or_path  # see configs/evaluation/videodepth.yaml
    logger = logging.getLogger("videodepth-infer")

    for idx_dataset, dataset_name in enumerate(all_eval_datasets, start=1):
        # 1. look up dataset config from configs/data
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset in global data information: {dataset_name}")
        dataset_info = all_data_info[dataset_name]

        # 2. get the sequence list
        if dataset_info.type == "video":
            # most of the datasets have many sequences of video
            seq_list = get_all_sequences(dataset_info)
            seq_list = filter_sequence_list(seq_list, load_sequence_list(hydra_cfg.sequence_selection_file))
        elif dataset_info.type == "mono":
            raise ValueError("dataset type `mono` is not supported for videodepth evaluation")
        else:
            raise ValueError(f"Unknown dataset type: {dataset_info.type}")

        output_root = osp.join(hydra_cfg.output_dir, dataset_name)
        logger.info(f"[{idx_dataset}/{len(all_eval_datasets)}] Infering videodepth on {dataset_name} dataset..., output to {osp.relpath(output_root, hydra_cfg.work_dir)}")
        dataset_info_resolved = OmegaConf.to_container(dataset_info, resolve=True)
        run_cfg = {
            "model_name": model_name,
            "pretrained_model_name_or_path": pretrained_model_name_or_path,
            "output_dir": hydra_cfg.output_dir,
            "load_img_size": hydra_cfg.load_img_size,
            "frame_selection_file": hydra_cfg.frame_selection_file,
            "sequence_selection_file": hydra_cfg.sequence_selection_file,
            "verbose": hydra_cfg.verbose,
            "overwrite": hydra_cfg.overwrite,
        }

        gpu_ids = list(hydra_cfg.gpu_ids) if hydra_cfg.gpu_ids is not None else []
        use_multi_gpu = hydra_cfg.device.startswith("cuda") and len(gpu_ids) > 1

        if use_multi_gpu:
            seq_chunks = _split_sequences(seq_list, len(gpu_ids))
            logger.info(f"Using multi-GPU inference on {gpu_ids}, {len(seq_chunks)} workers.")
            ctx = mp.get_context("spawn")
            processes = []
            for worker_idx, (gpu_id, seq_chunk) in enumerate(zip(gpu_ids, seq_chunks), start=1):
                proc = ctx.Process(
                    target=_worker_main,
                    args=(worker_idx, gpu_id, seq_chunk, dataset_name, dataset_info_resolved, run_cfg),
                )
                proc.start()
                processes.append(proc)

            failed = []
            for proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    failed.append(proc.pid)
            if failed:
                raise RuntimeError(f"videodepth multi-GPU workers failed: {failed}")
        else:
            device = hydra_cfg.device if hydra_cfg.device != "cuda" or not gpu_ids else f"cuda:{gpu_ids[0]}"
            logger.info(f"Using single-process inference on {device}.")
            _process_sequences(seq_list, dataset_name, dataset_info_resolved, run_cfg, device, f"{dataset_name}-single")


if __name__ == "__main__":
    set_default_arg("evaluation", "videodepth")
    os.environ["HYDRA_FULL_ERROR"] = '1'
    with torch.no_grad():
        main()
