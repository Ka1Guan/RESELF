import glob
import joblib
import logging
import multiprocessing as mp
import os
import os.path as osp

import hydra
import torch

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm


from reself.evaluation.common.files import (
    filter_sequence_files,
    filter_sequence_list,
    get_all_sequences,
    load_sequence_frame_map,
    load_sequence_list,
)
from reself.evaluation.common.interfaces import load_and_resize14
from reself.evaluation.common.messages import set_default_arg
from reself.evaluation.common.modeling import load_model


def matrix_to_rotation_6d(rotation_matrix: torch.Tensor) -> torch.Tensor:
    batch_dim = rotation_matrix.size()[:-2]
    return rotation_matrix[..., :2, :].contiguous().reshape(batch_dim + (6,))


def matrix_to_pose9d(camera_poses: torch.Tensor) -> torch.Tensor:
    if camera_poses.ndim != 3 or camera_poses.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected camera_poses with shape [T, 4, 4], got {tuple(camera_poses.shape)}"
        )
    rot6d = matrix_to_rotation_6d(camera_poses[:, :3, :3])
    translation = camera_poses[:, :3, 3]
    return torch.cat([rot6d, translation], dim=-1)


def infer_pose9d_with_max_frames(filelist, model, hydra_cfg, max_infer_frames, save_dtype):
    dtype_map = {"float16": torch.float16, "float32": torch.float32}
    if max_infer_frames in [None, 0] or max_infer_frames <= 0 or len(filelist) <= max_infer_frames:
        pred_poses, _ = infer_cameras_c2w_local(filelist, model, hydra_cfg)
        return matrix_to_pose9d(pred_poses).to(dtype_map[save_dtype]).cpu()

    logging.getLogger("export-trajectory").warning(
        f"Sequence has {len(filelist)} frames; splitting inference into chunks of "
        f"{max_infer_frames} and concatenating outputs."
    )
    pose9d_chunks = []
    for st in range(0, len(filelist), max_infer_frames):
        chunk_files = filelist[st : st + max_infer_frames]
        pred_poses, _ = infer_cameras_c2w_local(chunk_files, model, hydra_cfg)
        pose9d = matrix_to_pose9d(pred_poses).to(dtype_map[save_dtype]).cpu()
        pose9d_chunks.append(pose9d)
    return torch.cat(pose9d_chunks, dim=0)


def infer_cameras_c2w_local(filelist, model, hydra_cfg):
    imgs = load_and_resize14(
        filelist,
        new_width=hydra_cfg.load_img_size,
        device=hydra_cfg.device,
        verbose=hydra_cfg.verbose,
    )

    if hydra_cfg.device.startswith("cuda"):
        dtype = (
            torch.bfloat16
            if torch.cuda.get_device_capability(device=hydra_cfg.device)[0] >= 8
            else torch.float16
        )
        autocast_enabled = True
        device_type = "cuda"
    else:
        dtype = torch.float32
        autocast_enabled = False
        device_type = "cpu"

    with torch.no_grad():
        with torch.amp.autocast(
            device_type=device_type,
            dtype=dtype,
            enabled=autocast_enabled,
        ):
            pred = model(imgs)

    poses_c2w_all = pred["camera_poses"].cpu()
    return poses_c2w_all[0], None


def build_output_path(output_dir: str, dataset_name: str, save_suffix: str | None) -> str:
    filename = f"{dataset_name}-pi3_camframe_rootpose"
    if save_suffix is not None:
        filename += f"-{save_suffix}"
    return osp.join(output_dir, f"{filename}.pt")


def build_shard_output_path(
    output_dir: str,
    dataset_name: str,
    save_suffix: str | None,
    shard_idx: int,
    num_shards: int,
) -> str:
    final_path = build_output_path(output_dir, dataset_name, save_suffix)
    return final_path.replace(".pt", f".shard{shard_idx:02d}of{num_shards:02d}.pt")


def cleanup_existing_shards(output_dir: str, dataset_name: str, save_suffix: str | None):
    final_path = build_output_path(output_dir, dataset_name, save_suffix)
    shard_pattern = final_path.replace(".pt", ".shard*of*.pt")
    for shard_path in glob.glob(shard_pattern):
        os.remove(shard_path)


def _list_imgs_from_resolved_cfg(dataset_info: dict, seq: str, frame_map=None):
    filelist = sorted(
        glob.glob(f"{dataset_info['img']['path'].format(seq=seq)}/*.{dataset_info['img']['ext']}")
    )
    return filter_sequence_files(filelist, seq, frame_map)


def _split_sequences(seq_list, num_chunks):
    chunks = [[] for _ in range(num_chunks)]
    for idx, seq in enumerate(seq_list):
        chunks[idx % num_chunks].append(seq)
    return chunks


def _split_tasks(task_list, num_chunks):
    chunks = [[] for _ in range(num_chunks)]
    for idx, task in enumerate(task_list):
        chunks[idx % num_chunks].append(task)
    return chunks


def _parse_gt_window_key(window_key: str):
    if "_start_" not in window_key:
        raise ValueError(f"Invalid GT window key: {window_key}")
    seq_name, start_str = window_key.rsplit("_start_", 1)
    return seq_name, int(start_str)


def _load_gt_window_tasks(gt_window_pkl: str, selected_seq_list=None):
    gt_data = joblib.load(gt_window_pkl)
    if len(gt_data) == 0:
        raise ValueError(f"No entries found in GT window file: {gt_window_pkl}")

    window_keys = sorted(gt_data.keys())
    first_key = window_keys[0]
    first_payload = gt_data[first_key]
    if "aria_traj_T" not in first_payload:
        raise ValueError(f"Expected 'aria_traj_T' in GT window payload: {first_key}")
    window_size = int(first_payload["aria_traj_T"].shape[0])

    exact_window_keys = set()
    selected_seq_names = None
    if selected_seq_list is not None:
        exact_window_keys = {item for item in selected_seq_list if "_start_" in item}
        selected_seq_names = {item for item in selected_seq_list if "_start_" not in item}

    tasks = []
    for window_key in window_keys:
        seq_name, start_idx = _parse_gt_window_key(window_key)
        if selected_seq_list is not None:
            if window_key not in exact_window_keys and seq_name not in selected_seq_names:
                continue
        tasks.append(
            {
                "window_key": window_key,
                "seq_name": seq_name,
                "start_idx": start_idx,
                "window_size": window_size,
            }
        )

    del gt_data
    return tasks, window_size


def build_output_payload(
    feat_dict: dict,
    dataset_name: str,
    run_cfg: dict,
    worker_name: str | None = None,
):
    meta = {
        "feature_name": "pi3_camframe_rootpose",
        "feature_kind": "camtraj",
        "export_mode": run_cfg["export_mode"],
        "representation": "pi3_camera_pose_rot6d_trans",
        "pose6d_convention": "rows",
        "raw_pose_space": "metric_camera_pose_c2w",
        "source_model": run_cfg["model_name"],
        "pretrained_model_name_or_path": run_cfg["pretrained_model_name_or_path"],
        "dataset_name": dataset_name,
        "image_size": run_cfg["load_img_size"],
        "pose_eval_stride": run_cfg["pose_eval_stride"],
        "sequence_selection_file": run_cfg["sequence_selection_file"],
        "frame_selection_file": run_cfg["frame_selection_file"],
        "use_frame_selection": run_cfg["use_frame_selection"],
        "gt_window_pkl": run_cfg["gt_window_pkl"],
        "window_size": run_cfg["window_size"],
        "max_infer_frames": run_cfg["max_infer_frames"],
        "save_dtype": run_cfg["save_dtype"],
    }
    if worker_name is not None:
        meta["worker_name"] = worker_name
    return {"feats": feat_dict, "meta": meta}


def _process_sequences(seq_list, dataset_name, dataset_info, run_cfg, device, worker_name):
    if len(seq_list) == 0:
        return build_output_payload({}, dataset_name, run_cfg, worker_name=worker_name)

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    model = load_model(run_cfg["model_name"], run_cfg["pretrained_model_name_or_path"], device)
    frame_map = (
        load_sequence_frame_map(run_cfg["frame_selection_file"])
        if run_cfg["use_frame_selection"]
        else None
    )

    logger = logging.getLogger("export-trajectory")
    logger.info(f"[{worker_name}] Loaded {run_cfg['model_name']} on {device}, {len(seq_list)} sequences.")

    worker_cfg = OmegaConf.create(
        {
            "device": device,
            "load_img_size": run_cfg["load_img_size"],
            "verbose": run_cfg["verbose"],
        }
    )

    feat_dict = {}
    tbar = tqdm(seq_list, desc=f"[{worker_name}]", position=0)
    for seq in tbar:
        filelist = _list_imgs_from_resolved_cfg(dataset_info, seq, frame_map)
        filelist = filelist[:: run_cfg["pose_eval_stride"]]
        if len(filelist) == 0:
            logger.warning(f"[{worker_name}] Skip empty sequence after filtering: {seq}")
            continue

        pose9d = infer_pose9d_with_max_frames(
            filelist,
            model,
            worker_cfg,
            run_cfg["max_infer_frames"],
            run_cfg["save_dtype"],
        )
        feat_dict[seq] = pose9d
        tbar.set_postfix_str(f"{seq} frames={pose9d.shape[0]}")

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return build_output_payload(feat_dict, dataset_name, run_cfg, worker_name=worker_name)


def _process_gt_windows(task_list, dataset_name, dataset_info, run_cfg, device, worker_name):
    if len(task_list) == 0:
        return build_output_payload({}, dataset_name, run_cfg, worker_name=worker_name)

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    model = load_model(run_cfg["model_name"], run_cfg["pretrained_model_name_or_path"], device)
    dtype_map = {"float16": torch.float16, "float32": torch.float32}
    seq_file_cache = {}

    logger = logging.getLogger("export-trajectory")
    logger.info(f"[{worker_name}] Loaded {run_cfg['model_name']} on {device}, {len(task_list)} GT windows.")

    worker_cfg = OmegaConf.create(
        {
            "device": device,
            "load_img_size": run_cfg["load_img_size"],
            "verbose": run_cfg["verbose"],
        }
    )

    feat_dict = {}
    tbar = tqdm(task_list, desc=f"[{worker_name}]", position=0)
    for task in tbar:
        window_key = task["window_key"]
        seq_name = task["seq_name"]
        start_idx = task["start_idx"]
        window_size = task["window_size"]

        if seq_name not in seq_file_cache:
            seq_file_cache[seq_name] = _list_imgs_from_resolved_cfg(dataset_info, seq_name, frame_map=None)
        filelist = seq_file_cache[seq_name]

        end_idx = start_idx + window_size
        if end_idx > len(filelist):
            raise ValueError(
                f"[{worker_name}] Window {window_key} requests frames [{start_idx}:{end_idx}), "
                f"but sequence {seq_name} only has {len(filelist)} frames."
            )
        window_files = filelist[start_idx:end_idx]
        pred_poses, _ = infer_cameras_c2w_local(window_files, model, worker_cfg)
        pose9d = matrix_to_pose9d(pred_poses).to(dtype_map[run_cfg["save_dtype"]]).cpu()
        feat_dict[window_key] = pose9d
        tbar.set_postfix_str(f"{window_key} frames={pose9d.shape[0]}")

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return build_output_payload(feat_dict, dataset_name, run_cfg, worker_name=worker_name)


def _worker_main(
    shard_idx: int,
    num_shards: int,
    gpu_id: int,
    seq_list,
    dataset_name,
    dataset_info,
    run_cfg,
    shard_output_path: str,
):
    device = f"cuda:{gpu_id}"
    worker_name = f"{dataset_name}-gpu{gpu_id}"
    payload = _process_sequences(seq_list, dataset_name, dataset_info, run_cfg, device, worker_name)
    torch.save(payload, shard_output_path)
    print(f"[{worker_name}] Saved {len(payload['feats'])} sequences to {shard_output_path}")


def _worker_main_gt_windows(
    shard_idx: int,
    num_shards: int,
    gpu_id: int,
    task_list,
    dataset_name,
    dataset_info,
    run_cfg,
    shard_output_path: str,
):
    device = f"cuda:{gpu_id}"
    worker_name = f"{dataset_name}-gpu{gpu_id}"
    payload = _process_gt_windows(task_list, dataset_name, dataset_info, run_cfg, device, worker_name)
    torch.save(payload, shard_output_path)
    print(f"[{worker_name}] Saved {len(payload['feats'])} GT windows to {shard_output_path}")


def merge_shards(shard_paths, final_path: str, keep_shards: bool):
    merged_feats = {}
    merged_meta = None

    for shard_path in shard_paths:
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        shard_feats = shard.get("feats", {})
        overlap = set(merged_feats).intersection(shard_feats)
        if overlap:
            raise ValueError(f"Duplicate sequences found while merging shards: {sorted(overlap)[:5]}")
        merged_feats.update(shard_feats)
        if merged_meta is None:
            merged_meta = dict(shard.get("meta", {}))

    if merged_meta is None:
        merged_meta = {}
    merged_meta["num_shards"] = len(shard_paths)
    merged_meta["merged_from_shards"] = [osp.basename(path) for path in shard_paths]

    os.makedirs(osp.dirname(final_path), exist_ok=True)
    torch.save({"feats": merged_feats, "meta": merged_meta}, final_path)

    if not keep_shards:
        for shard_path in shard_paths:
            os.remove(shard_path)


@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):
    all_export_datasets: DictConfig = hydra_cfg.eval_datasets
    all_data_info: DictConfig = hydra_cfg.data
    model_name: str = hydra_cfg.model.model_name
    pretrained_model_name_or_path: str = hydra_cfg.model.pretrained_model_name_or_path
    logger = logging.getLogger("export-trajectory")

    os.makedirs(hydra_cfg.output_dir, exist_ok=True)
    selected_seq_list = load_sequence_list(hydra_cfg.sequence_selection_file)
    export_mode = str(getattr(hydra_cfg, "export_mode", "full_sequence"))
    use_frame_selection = bool(getattr(hydra_cfg, "use_frame_selection", False))

    if export_mode not in ["full_sequence", "gt_window"]:
        raise ValueError(f"Unknown export_mode: {export_mode}")

    if hydra_cfg.frame_selection_file is not None and not use_frame_selection and export_mode == "full_sequence":
        logger.info(
            "Ignoring frame_selection_file because use_frame_selection=False. "
            "All frames in each selected sequence will be exported."
        )
    if export_mode == "gt_window":
        if hydra_cfg.pose_eval_stride != 1:
            raise ValueError(
                f"export_mode=gt_window requires pose_eval_stride=1, got {hydra_cfg.pose_eval_stride}"
            )
        if hydra_cfg.frame_selection_file is not None:
            logger.info(
                "Ignoring frame_selection_file because export_mode=gt_window uses "
                "window definitions from gt_window_pkl."
            )
        gt_window_pkl = getattr(hydra_cfg, "gt_window_pkl", None)
        if gt_window_pkl in [None, ""]:
            raise ValueError("export_mode=gt_window requires gt_window_pkl to be set.")
        gt_tasks_all, gt_window_size = _load_gt_window_tasks(gt_window_pkl, selected_seq_list=selected_seq_list)
        logger.info(f"Loaded {len(gt_tasks_all)} GT windows from {gt_window_pkl} (window_size={gt_window_size}).")
    else:
        gt_window_pkl = None
        gt_tasks_all = None
        gt_window_size = None

    for idx_dataset, dataset_name in enumerate(all_export_datasets, start=1):
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        dataset_info = all_data_info[dataset_name]

        output_path = build_output_path(
            hydra_cfg.output_dir,
            dataset_name,
            getattr(hydra_cfg, "save_suffix", None),
        )
        if osp.isfile(output_path) and not hydra_cfg.overwrite:
            logger.info(f"[{idx_dataset}/{len(all_export_datasets)}] Skip {dataset_name}, existing file: {output_path}")
            continue

        if export_mode == "gt_window":
            task_list = gt_tasks_all
            logger.info(
                f"[{idx_dataset}/{len(all_export_datasets)}] Exporting pi3_camframe_rootpose on "
                f"{dataset_name} for {len(task_list)} GT windows..."
            )
        else:
            seq_list = get_all_sequences(dataset_info)
            seq_list = filter_sequence_list(seq_list, selected_seq_list)
            logger.info(
                f"[{idx_dataset}/{len(all_export_datasets)}] Exporting pi3_camframe_rootpose on "
                f"{dataset_name} for {len(seq_list)} sequences..."
            )

        dataset_info_resolved = OmegaConf.to_container(dataset_info, resolve=True)
        run_cfg = {
            "model_name": model_name,
            "pretrained_model_name_or_path": pretrained_model_name_or_path,
            "export_mode": export_mode,
            "load_img_size": hydra_cfg.load_img_size,
            "pose_eval_stride": hydra_cfg.pose_eval_stride,
            "sequence_selection_file": hydra_cfg.sequence_selection_file,
            "frame_selection_file": hydra_cfg.frame_selection_file,
            "use_frame_selection": use_frame_selection,
            "gt_window_pkl": gt_window_pkl,
            "window_size": gt_window_size,
            "max_infer_frames": getattr(hydra_cfg, "max_infer_frames", None),
            "save_dtype": hydra_cfg.save_dtype,
            "verbose": hydra_cfg.verbose,
        }

        gpu_ids = list(hydra_cfg.gpu_ids) if hydra_cfg.gpu_ids is not None else []
        use_multi_gpu = hydra_cfg.device.startswith("cuda") and len(gpu_ids) > 1

        if use_multi_gpu:
            cleanup_existing_shards(hydra_cfg.output_dir, dataset_name, getattr(hydra_cfg, "save_suffix", None))
            if export_mode == "gt_window":
                raw_chunks = _split_tasks(task_list, len(gpu_ids))
                worker_assignments = [
                    (gpu_id, task_chunk)
                    for gpu_id, task_chunk in zip(gpu_ids, raw_chunks)
                    if len(task_chunk) > 0
                ]
            else:
                raw_chunks = _split_sequences(seq_list, len(gpu_ids))
                worker_assignments = [
                    (gpu_id, seq_chunk)
                    for gpu_id, seq_chunk in zip(gpu_ids, raw_chunks)
                    if len(seq_chunk) > 0
                ]
            logger.info(
                f"Using multi-GPU export on {gpu_ids}, {len(worker_assignments)} workers. "
                f"Final output: {output_path}"
            )

            ctx = mp.get_context("spawn")
            processes = []
            shard_paths = []
            num_shards = len(worker_assignments)
            for shard_idx, (gpu_id, seq_chunk) in enumerate(worker_assignments):
                shard_output_path = build_shard_output_path(
                    hydra_cfg.output_dir,
                    dataset_name,
                    getattr(hydra_cfg, "save_suffix", None),
                    shard_idx,
                    num_shards,
                )
                proc = ctx.Process(
                    target=_worker_main_gt_windows if export_mode == "gt_window" else _worker_main,
                    args=(
                        shard_idx,
                        num_shards,
                        gpu_id,
                        seq_chunk,
                        dataset_name,
                        dataset_info_resolved,
                        run_cfg,
                        shard_output_path,
                    ),
                )
                proc.start()
                processes.append(proc)
                shard_paths.append(shard_output_path)

            failed = []
            for proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    failed.append(proc.pid)
            if failed:
                raise RuntimeError(f"export_camframe_rootpose multi-GPU workers failed: {failed}")

            merge_shards(shard_paths, output_path, hydra_cfg.keep_shards)
            logger.info(f"Merged {len(shard_paths)} shards -> {output_path}")
        else:
            device = hydra_cfg.device if hydra_cfg.device != "cuda" or not gpu_ids else f"cuda:{gpu_ids[0]}"
            logger.info(f"Using single-process export on {device}.")
            if export_mode == "gt_window":
                payload = _process_gt_windows(
                    task_list,
                    dataset_name,
                    dataset_info_resolved,
                    run_cfg,
                    device,
                    f"{dataset_name}-single",
                )
            else:
                payload = _process_sequences(
                    seq_list,
                    dataset_name,
                    dataset_info_resolved,
                    run_cfg,
                    device,
                    f"{dataset_name}-single",
                )
            torch.save(payload, output_path)
            logger.info(f"Saved {len(payload['feats'])} entries to {output_path}")


if __name__ == "__main__":
    set_default_arg("evaluation", "export-trajectory")
    os.environ["HYDRA_FULL_ERROR"] = "1"
    main()
