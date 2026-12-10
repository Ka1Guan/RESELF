import argparse
import csv
import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm.auto import tqdm

from reself.paths import geometry_checkpoint_path, motion_checkpoint_path, motion_data_path, motion_file_path, OUTPUTS


from reself.motion.datasets.ee4d_motion_dataset import EE4D_Motion_Dataset
from reself.motion.datasets.representation_utils import repre_to_full_sequence
from reself.evaluation.motion.metrics import get_clip_metrics
from reself.evaluation.common.interfaces import load_and_resize14
from reself.evaluation.common.modeling import load_model


def _build_rgb_maps(rgb_dir):
    png_map = {}
    jpg_map = {}
    for name in sorted(os.listdir(rgb_dir)):
        path = os.path.join(rgb_dir, name)
        stem, ext = os.path.splitext(name)
        if ext == ".png" and stem.isdigit():
            png_map[int(stem)] = path
        elif ext == ".jpg" and stem.startswith("frame_"):
            frame_id = stem.split("_", 1)[1]
            if frame_id.isdigit():
                jpg_map[int(frame_id)] = path
    return png_map, jpg_map


def _get_rgb_maps(seq_name, bodyscene_dir, split, rgb_maps_cache=None):
    rgb_dir = os.path.join(bodyscene_dir, split, seq_name, "rgb")
    if not os.path.isdir(rgb_dir):
        return None

    if rgb_maps_cache is None:
        return _build_rgb_maps(rgb_dir)
    if rgb_dir not in rgb_maps_cache:
        rgb_maps_cache[rgb_dir] = _build_rgb_maps(rgb_dir)
    return rgb_maps_cache[rgb_dir]


def _resolve_bodyscene_window(
    seq_name,
    start_idx_30fps,
    end_idx_30fps,
    bodyscene_dir,
    split,
    prefer_png=True,
    rgb_maps_cache=None,
):
    maps = _get_rgb_maps(seq_name, bodyscene_dir, split, rgb_maps_cache)
    if maps is None:
        return None
    png_map, jpg_map = maps
    local_start = int(start_idx_30fps) // 3
    local_end = int(end_idx_30fps) // 3
    filelist = []
    for frame_id in range(local_start, local_end + 1):
        if prefer_png and frame_id in png_map:
            filelist.append(png_map[frame_id])
        elif frame_id in jpg_map:
            filelist.append(jpg_map[frame_id])
        elif frame_id in png_map:
            filelist.append(png_map[frame_id])
        else:
            return None
    return filelist


def _resolve_bodyscene_frame_indices(
    seq_name,
    frame_indices,
    bodyscene_dir,
    split,
    prefer_png=True,
    rgb_maps_cache=None,
):
    maps = _get_rgb_maps(seq_name, bodyscene_dir, split, rgb_maps_cache)
    if maps is None:
        return None
    png_map, jpg_map = maps
    filelist = []
    for frame_id in frame_indices:
        frame_id = int(frame_id)
        if prefer_png and frame_id in png_map:
            filelist.append(png_map[frame_id])
        elif frame_id in jpg_map:
            filelist.append(jpg_map[frame_id])
        elif frame_id in png_map:
            filelist.append(png_map[frame_id])
        else:
            return None
    return filelist


def _parse_gt_key(key):
    if "_start_" not in key:
        return key, None
    seq_name, start = key.rsplit("_start_", 1)
    return seq_name, int(start)


def _load_gt_window_data(args):
    gt_path = os.path.join(motion_data_path(args.data_dir), args.gt_filename)
    return joblib.load(gt_path)


def _load_gt_window_tasks(args, gt=None):
    owns_gt = gt is None
    if gt is None:
        gt = _load_gt_window_data(args)
    tasks = []
    for key, payload in gt.items():
        seq_name, start = _parse_gt_key(key)
        frame_indices = payload.get("frame_indices")
        if frame_indices is None:
            if start is None:
                raise ValueError(f"GT key {key} does not contain frame_indices or _start_.")
            frame_count = int(payload["aria_traj_T"].shape[0])
            frame_indices = torch.arange(start, start + frame_count, dtype=torch.long)
        frame_indices = torch.as_tensor(frame_indices).long()
        tasks.append(
            {
                "key": key,
                "seq_name": seq_name,
                "frame_indices": frame_indices,
            }
        )
    if owns_gt:
        del gt
    return tasks


def _device_autocast_dtype(device):
    if not str(device).startswith("cuda"):
        return torch.float32, False
    major = torch.cuda.get_device_capability(device=None if str(device) == "cuda" else device)[0]
    return (torch.bfloat16 if major >= 8 else torch.float16), True


def _make_dataset(args):
    return EE4D_Motion_Dataset(
        data_dir=args.data_dir,
        split=args.split,
        repre_type="pi3_localroot_beta",
        cond_img_feat=False,
        cond_traj=True,
        cond_betas=False,
        window=args.window,
        img_feat_type="pi3_imgreg",
        traj_feat_type=None,
        bodyscene_dir=args.bodyscene_dir,
        stats_filename=args.stats_filename,
    )


def _load_source_uem_online_model(args):
    from reself.geometry.models.joint import JointModel

    model = JointModel(
        pos_type="rope100",
        freeze_encoder=False,
        use_multimodal=True,
        with_prior=False,
        use_checkpoint=False,
        ckpt=args.scene_checkpoint,
        uem_exp_path=args.motion_exp_dir,
        uem_ckpt_path=args.motion_checkpoint,
        uem_stats_path=motion_file_path(args.data_dir, args.stats_filename),
        freeze_pi3=True,
        train_uem=False,
        train_camera_head=False,
        uem_motion_target_mode="online_pi3",
        detach_online_uem_motion=True,
        load_uem_checkpoint=True,
        uem_img_condition_mode=args.uem_img_condition_mode,
    )
    for param in model.parameters():
        param.requires_grad_(False)
    print(f"Loaded scene model from {args.scene_checkpoint}")
    print(f"Loaded motion model exp from {args.motion_exp_dir}")
    if args.motion_checkpoint:
        print(f"Loaded motion model ckpt from {args.motion_checkpoint}")
    else:
        print(f"Loaded motion model ckpt from {motion_checkpoint_path(args.motion_exp_dir)}")
    print(f"Motion image condition mode: {args.uem_img_condition_mode}")
    return model.to(args.device).eval()


def _build_pred_record(ds, seq_name, motion_norm, traj_raw):
    motion = ds.denormalize(motion_norm.cpu(), "motion")
    traj = traj_raw.cpu().float()
    seq_data = ds.motion_data[seq_name]
    aria_traj_T, smpl_params_full, _ = repre_to_full_sequence(
        "pi3_localroot_beta",
        motion,
        traj,
        ds.smpl,
        seq_data["smpl_params"]["betas"],
        seq_data.get("body_root_offset"),
    )
    return {
        "smpl_params": smpl_params_full,
        "aria_traj_T": aria_traj_T,
        "traj_repre": traj,
        "motion_repre": motion,
    }


def _safe_output_name(name):
    return str(name).replace("/", "__")


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def _to_jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    return value


def _save_pred_record(seq_dir, key, seq_name, frame_indices, pred_record):
    os.makedirs(seq_dir, exist_ok=True)
    np.save(os.path.join(seq_dir, "pred_aria_traj_T.npy"), _to_numpy(pred_record["aria_traj_T"]))
    np.save(os.path.join(seq_dir, "pred_traj_repre.npy"), _to_numpy(pred_record["traj_repre"]))
    np.save(os.path.join(seq_dir, "pred_motion_repre.npy"), _to_numpy(pred_record["motion_repre"]))
    np.savez_compressed(
        os.path.join(seq_dir, "pred_smpl_params.npz"),
        **{k: _to_numpy(v) for k, v in pred_record["smpl_params"].items()},
    )
    metadata = {
        "key": key,
        "seq_name": seq_name,
        "num_frames": int(len(frame_indices)),
        "frame_indices": [int(x) for x in frame_indices],
    }
    with open(os.path.join(seq_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def _write_metric_txt(path, metrics):
    with open(path, "w", encoding="utf-8") as f:
        for key in sorted(metrics):
            value = metrics[key]
            if isinstance(value, (float, int, np.floating, np.integer)):
                f.write(f"{key}: {float(value):.8f}\n")
            else:
                f.write(f"{key}: {value}\n")


def _write_csv_rows(path, rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _to_jsonable(row.get(key, "")) for key in fieldnames})


def _summarize_metric_rows(rows):
    metadata_keys = {"dataset", "seq", "source_seq", "num_frames"}
    summary = {"num_sequences": len(rows)}
    metric_keys = sorted({key for row in rows for key in row if key not in metadata_keys})
    for key in metric_keys:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (float, int, np.floating, np.integer)):
                values.append(float(value))
        if values:
            summary[key] = float(np.mean(values))
    return summary


def _load_metric_rows(dataset_output_root):
    rows = []
    if not os.path.isdir(dataset_output_root):
        return rows
    for name in sorted(os.listdir(dataset_output_root)):
        metrics_path = os.path.join(dataset_output_root, name, "metrics.json")
        if not os.path.isfile(metrics_path):
            continue
        with open(metrics_path, "r", encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def _write_summary_outputs(dataset_output_root, seq_metrics_path, summary_metrics_path):
    rows = _load_metric_rows(dataset_output_root)
    if not rows:
        print(f"No metrics.json files found under {dataset_output_root}; summary not written.")
        return
    _write_csv_rows(seq_metrics_path, rows)
    _write_csv_rows(summary_metrics_path, [_summarize_metric_rows(rows)])
    print(f"Saved per-sequence metrics to {seq_metrics_path}")
    print(f"Saved aggregate metrics to {summary_metrics_path}")


def _compute_metrics_for_record(gt_record, pred_record, smpl, metric_profile):
    gt_aria_traj_T = gt_record["aria_traj_T"]
    gt_traj_repre = gt_record.get("traj_repre")
    gt_smpl_params = gt_record["smpl_params"]
    nf_gt = len(gt_smpl_params["global_orient"])

    pred_aria_traj_T = pred_record["aria_traj_T"]
    pred_traj_repre = pred_record.get("traj_repre")
    pred_smpl_params = pred_record["smpl_params"]
    nf_pred = len(pred_smpl_params["global_orient"])
    nf = min(nf_gt, nf_pred)
    if nf == 0:
        return None, 0

    metrics = get_clip_metrics(
        gt_aria_traj_T,
        pred_aria_traj_T,
        gt_smpl_params,
        pred_smpl_params,
        smpl,
        st=0,
        en=nf,
        metric_profile=metric_profile,
        gt_traj_repre=gt_traj_repre,
        pred_traj_repre=pred_traj_repre,
    )
    for seg_start in range(0, nf, 20):
        seg_end = min(seg_start + 20, nf)
        metrics_seg = get_clip_metrics(
            gt_aria_traj_T,
            pred_aria_traj_T,
            gt_smpl_params,
            pred_smpl_params,
            smpl,
            st=seg_start,
            en=seg_end,
            metric_profile=metric_profile,
            gt_traj_repre=gt_traj_repre,
            pred_traj_repre=pred_traj_repre,
        )
        for key, value in metrics_seg.items():
            metrics[f"{key}_seg_{seg_start}"] = value
    return metrics, nf


def _batched_by_length(items, batch_size, length_fn):
    groups = {}
    for item in items:
        groups.setdefault(int(length_fn(item)), []).append(item)

    batches = []
    for length in sorted(groups.keys(), reverse=True):
        group = groups[length]
        for start in range(0, len(group), batch_size):
            batches.append(group[start : start + batch_size])
    return batches


def main():
    data_dir = os.environ.get("UEM_DATA_ROOT")
    bodyscene_dir = os.environ.get("EE4D_BODYSCENE_ROOT")
    parser = argparse.ArgumentParser(
        description="Evaluate motion reconstruction conditioned on scene features and camera trajectories."
    )
    parser.add_argument("--model_path", default=geometry_checkpoint_path(OUTPUTS / "stage3", "stage3_joint.bin"))
    parser.add_argument("--model_load_mode", choices=["joint", "separate"], default="joint")
    parser.add_argument("--scene_checkpoint", default=geometry_checkpoint_path(OUTPUTS / "stage1", "stage1_scene.bin"))
    parser.add_argument("--motion_exp_dir", default=str(OUTPUTS / "stage2"))
    parser.add_argument("--motion_checkpoint", default=None)
    parser.add_argument("--uem_img_condition_mode", default="register_tokens_2048")
    parser.add_argument("--data_dir", default=data_dir, required=data_dir is None)
    parser.add_argument("--bodyscene_dir", default=bodyscene_dir, required=bodyscene_dir is None)
    parser.add_argument(
        "--output_dir",
        default=str(OUTPUTS / "evaluation/joint_motion"),
    )
    parser.add_argument("--split", default="val")
    parser.add_argument("--window", type=int, default=80)
    parser.add_argument("--stats_filename", default="reself_motion_stats_80window.pt")
    parser.add_argument("--gt_filename", default="ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_frames80_stepmax10.pkl")
    parser.add_argument("--metric_profile", default="legacy", choices=["legacy", "pi3_camframe", "evo"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load_img_size", type=int, default=448)
    parser.add_argument("--eval_mode", choices=["gt_windows", "dataset_stride"], default="gt_windows")
    parser.add_argument("--eval_index_stride", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=-1, help="Use 0 for load-only dry run; negative means all.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--save_legacy_pkl", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--skip_summary", action="store_true")
    parser.add_argument("--summary_only", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError(f"--num_shards must be >= 1, got {args.num_shards}.")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"--shard_id must be in [0, {args.num_shards}), got {args.shard_id}.")
    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}.")

    os.makedirs(args.output_dir, exist_ok=True)
    preds_path = os.path.join(args.output_dir, "preds_ee4d_recon.pkl")
    dataset_name = "ee4d"
    dataset_output_root = os.path.join(args.output_dir, dataset_name)
    seq_metrics_path = os.path.join(dataset_output_root, "seq_metrics.csv")
    summary_metrics_path = os.path.join(args.output_dir, f"{dataset_name}-metric-recon.csv")
    os.makedirs(dataset_output_root, exist_ok=True)
    if args.overwrite:
        for path in [seq_metrics_path, summary_metrics_path]:
            if os.path.exists(path):
                os.remove(path)

    if args.summary_only:
        _write_summary_outputs(dataset_output_root, seq_metrics_path, summary_metrics_path)
        return

    if args.num_shards > 1 and not args.skip_summary:
        print("Sharded inference detected; skipping summary in this shard. Run --summary_only after all shards finish.")
        args.skip_summary = True

    ds = _make_dataset(args)
    if args.model_load_mode == "separate":
        model = _load_source_uem_online_model(args)
    else:
        os.environ["MOTION_EXP_DIR"] = args.motion_exp_dir
        model = load_model("joint", args.model_path, args.device)
    expected_window = int(getattr(model.uem_bridge, "window", args.window))
    if args.model_load_mode == "integrated_ckpt":
        print(f"Loaded integrated {args.model_name} from {args.model_path}")
    print(f"Dataset segments: {len(ds)}; Motion window: {expected_window}")

    if args.max_samples == 0:
        print("Dry run requested; model and dataset loaded successfully.")
        return

    if args.eval_mode != "gt_windows" and not args.skip_metrics:
        raise ValueError("Per-window motion metrics currently require --eval_mode gt_windows.")

    gt_records = None
    if args.eval_mode == "gt_windows":
        gt_records = _load_gt_window_data(args) if not args.skip_metrics else None
        tasks = _load_gt_window_tasks(args, gt_records)
        total_tasks = len(tasks)
        tasks = [task for idx, task in enumerate(tasks) if idx % args.num_shards == args.shard_id]
        if args.max_samples > 0:
            tasks = tasks[: args.max_samples]
        if args.num_shards > 1:
            print(f"Shard {args.shard_id}/{args.num_shards}: {len(tasks)} of {total_tasks} GT windows.")
        batches = _batched_by_length(tasks, args.batch_size, lambda task: len(task["frame_indices"]))
    else:
        indices = list(range(0, len(ds), args.eval_index_stride))
        total_tasks = len(indices)
        indices = [idx for pos, idx in enumerate(indices) if pos % args.num_shards == args.shard_id]
        if args.max_samples > 0:
            indices = indices[: args.max_samples]
        if args.num_shards > 1:
            print(f"Shard {args.shard_id}/{args.num_shards}: {len(indices)} of {total_tasks} dataset-stride samples.")
        batches = [indices[start : start + args.batch_size] for start in range(0, len(indices), args.batch_size)]

    all_preds = {} if args.save_legacy_pkl else None
    metric_rows = []
    processed = 0
    skipped = 0
    rgb_maps_cache = {}
    dtype, autocast_enabled = _device_autocast_dtype(args.device)

    iterator = tqdm(batches, desc=f"RE-SELF motion evaluation (batch={args.batch_size})")
    for batch_items in iterator:
        pending = []
        if args.eval_mode == "gt_windows":
            for task in batch_items:
                key = task["key"]
                seq_name = task["seq_name"]
                frame_indices = task["frame_indices"]
                filelist = _resolve_bodyscene_frame_indices(
                    seq_name,
                    frame_indices,
                    args.bodyscene_dir,
                    args.split,
                    rgb_maps_cache=rgb_maps_cache,
                )
                valid_len = len(frame_indices)
                if filelist is None or valid_len == 0 or valid_len > expected_window:
                    skipped += 1
                    continue
                seq_dir = os.path.join(dataset_output_root, _safe_output_name(key))
                metrics_json_path = os.path.join(seq_dir, "metrics.json")
                if not args.overwrite and not args.skip_metrics and os.path.exists(metrics_json_path):
                    with open(metrics_json_path, "r", encoding="utf-8") as f:
                        metric_rows.append(json.load(f))
                    processed += 1
                    continue
                pending.append(
                    {
                        "key": key,
                        "seq_name": seq_name,
                        "frame_indices": frame_indices,
                        "filelist": filelist,
                        "valid_len": valid_len,
                        "seq_dir": seq_dir,
                        "metrics_json_path": metrics_json_path,
                    }
                )
        else:
            for idx in batch_items:
                sample = ds.process_sample_for_task(ds[idx], "recon")
                seq_name = sample["misc"]["seq_name"]
                start_idx = int(sample["misc"]["start_idx"])
                end_idx = int(sample["misc"]["end_idx"])
                filelist = _resolve_bodyscene_window(
                    seq_name,
                    start_idx,
                    end_idx,
                    args.bodyscene_dir,
                    args.split,
                    rgb_maps_cache=rgb_maps_cache,
                )
                valid_len = len(filelist) if filelist is not None else 0
                if filelist is None or valid_len != expected_window:
                    skipped += 1
                    continue
                key = f"{seq_name}_start_{start_idx // 3}"
                frame_indices = torch.arange(start_idx // 3, start_idx // 3 + valid_len, dtype=torch.long)
                seq_dir = os.path.join(dataset_output_root, _safe_output_name(key))
                metrics_json_path = os.path.join(seq_dir, "metrics.json")
                if not args.overwrite and not args.skip_metrics and os.path.exists(metrics_json_path):
                    with open(metrics_json_path, "r", encoding="utf-8") as f:
                        metric_rows.append(json.load(f))
                    processed += 1
                    continue
                pending.append(
                    {
                        "key": key,
                        "seq_name": seq_name,
                        "frame_indices": frame_indices,
                        "filelist": filelist,
                        "valid_len": valid_len,
                        "seq_dir": seq_dir,
                        "metrics_json_path": metrics_json_path,
                    }
                )

        if len(pending) == 0:
            continue

        batch_valid_len = pending[0]["valid_len"]
        if any(item["valid_len"] != batch_valid_len for item in pending):
            raise RuntimeError("Internal batching error: mixed window lengths entered one scene-model batch.")

        imgs = torch.cat(
            [
                load_and_resize14(
                    item["filelist"],
                    new_width=args.load_img_size,
                    device=args.device,
                    verbose=False,
                )
                for item in pending
            ],
            dim=0,
        )
        valid_frames = torch.zeros(len(pending), expected_window, dtype=torch.long, device=args.device)
        valid_frames[:, :batch_valid_len] = 1
        with torch.no_grad():
            with torch.amp.autocast(
                device_type="cuda" if str(args.device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=autocast_enabled,
            ):
                pred = model.sample_uem_motion(
                    imgs,
                    uem_valid_frames=valid_frames,
                )

        for batch_idx, item in enumerate(pending):
            key = item["key"]
            seq_name = item["seq_name"]
            frame_indices = item["frame_indices"]
            valid_len = item["valid_len"]
            seq_dir = item["seq_dir"]
            metrics_json_path = item["metrics_json_path"]

            motion_norm = pred["motion"][batch_idx, :valid_len].detach().cpu()
            traj_raw = pred["traj"][batch_idx, :valid_len].detach().cpu()
            pred_record = _build_pred_record(ds, seq_name, motion_norm, traj_raw)
            _save_pred_record(seq_dir, key, seq_name, frame_indices, pred_record)

            if all_preds is not None:
                all_preds[key] = pred_record

            if not args.skip_metrics:
                metrics, nf = _compute_metrics_for_record(
                    gt_records[key],
                    pred_record,
                    ds.smpl,
                    args.metric_profile,
                )
                if metrics is not None:
                    _write_metric_txt(os.path.join(seq_dir, "eval_metric.txt"), metrics)
                    metric_row = {
                        "dataset": dataset_name,
                        "seq": key,
                        "source_seq": seq_name,
                        "num_frames": nf,
                        **metrics,
                    }
                    with open(metrics_json_path, "w", encoding="utf-8") as f:
                        json.dump({k: _to_jsonable(v) for k, v in metric_row.items()}, f, indent=2)
                    metric_rows.append(metric_row)

            processed += 1
        iterator.set_postfix_str(f"processed={processed} skipped={skipped}")

    if all_preds is not None:
        joblib.dump(all_preds, preds_path)
        print(f"Saved motion predictions to {preds_path}")

    if metric_rows and not args.skip_summary:
        _write_csv_rows(seq_metrics_path, metric_rows)
        _write_csv_rows(summary_metrics_path, [_summarize_metric_rows(metric_rows)])
        print(f"Saved per-sequence metrics to {seq_metrics_path}")
        print(f"Saved aggregate metrics to {summary_metrics_path}")
    print(f"Processed={processed}; skipped={skipped}; per-sequence outputs: {dataset_output_root}")


if __name__ == "__main__":
    main()
