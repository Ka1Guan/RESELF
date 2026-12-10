import os
import os.path as osp
from hashlib import sha256

import numpy as np
import torch
from PIL import Image

from reself.paths import motion_data_path
from reself.training.datasets.base.base_dataset import BaseDataset
from reself.training.datasets.motion_targets import MotionTargetBuilder
from reself.motion.datasets.feats import TrajectoryFeats


class JointDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        split=None,
        uem_data_dir="data/ee4d_motion",
        uem_stats_filename="reself_motion_stats_80window.pt",
        uem_traj_feat_type="raw_cam_traj",
        uem_window=80,
        return_uem_online_motion_inputs=False,
        verbose=False,
        prefer_png=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if data_root is None:
            raise ValueError("data_root is required")

        self.dataset_label = "EE4D"
        self.verbose = verbose
        self.prefer_png = prefer_png
        self.uem_data_dir = uem_data_dir
        self.uem_traj_feat_type = uem_traj_feat_type
        self.uem_window = int(uem_window)
        self.return_uem_online_motion_inputs = bool(return_uem_online_motion_inputs)
        self.split = split or ("train" if self.mode == "train" else "val")
        self.data_root = osp.join(data_root, self.split)

        motion_path = osp.join(motion_data_path(self.uem_data_dir), f"ee_{self.split}.pt")
        print(f"[{self.dataset_label}] Loading UEM motion data from {motion_path}", flush=True)
        self.motion_data = torch.load(motion_path, map_location="cpu", weights_only=False)
        self.traj_feats = TrajectoryFeats(
            data_dir=self.uem_data_dir,
            split=self.split,
            traj_feat_type=self.uem_traj_feat_type,
        )
        traj_seq_names = self.traj_feats.get_available_seq_names()
        bodyscene_sequences = sorted(
            seq for seq in os.listdir(self.data_root) if osp.isdir(osp.join(self.data_root, seq))
        )
        self.sequences = sorted(
            [
                seq
                for seq in self.motion_data.keys()
                if seq in traj_seq_names and seq in bodyscene_sequences
            ]
        )

        data_id = sha256(osp.realpath(self.data_root).encode()).hexdigest()[:12]
        cache_path = osp.join("data", "dataset_cache", f"ee4d_uem_{self.split}_{data_id}_{self.uem_window}_frames.npy")
        cache = np.load(cache_path, allow_pickle=True).item() if osp.exists(cache_path) else {}
        if list(cache.get("sequences", [])) == self.sequences:
            self.sequence_frame_table = cache["sequence_frame_table"]
            self.window_records = cache["window_records"]
        else:
            self.sequence_frame_table = self._load_or_scan_sequence_frame_table(bodyscene_sequences)
            self.window_records = self._build_window_records()
            os.makedirs(osp.dirname(cache_path), exist_ok=True)
            np.save(
                cache_path,
                {
                    "sequences": self.sequences,
                    "sequence_frame_table": self.sequence_frame_table,
                    "window_records": self.window_records,
                },
                allow_pickle=True,
            )

        self.seq_to_index = {seq: idx for idx, seq in enumerate(self.sequences)}
        self.motion_builder = MotionTargetBuilder(
            data_dir=self.uem_data_dir,
            stats_filename=uem_stats_filename,
        )
        self._motion_cache = {}
        self._online_motion_inputs_cache = {}
        print(
            f"[{self.dataset_label}] Found {len(self.sequences)} sequences and "
            f"{len(self.window_records)} full {self.uem_window}-frame UEM windows in {self.data_root}",
            flush=True,
        )

    def _records_to_frame_table(self, records):
        if isinstance(records, dict):
            return records
        return {int(frame_id): (rgb_path, cam_path, depth_path) for frame_id, rgb_path, cam_path, depth_path in records}

    def _load_or_scan_sequence_frame_table(self, bodyscene_sequences):
        data_id = sha256(osp.realpath(self.data_root).encode()).hexdigest()[:12]
        base_cache_path = osp.join("data", "dataset_cache", f"ee4d_{self.split}_{data_id}_frames.npy")
        if osp.exists(base_cache_path):
            cache = np.load(base_cache_path, allow_pickle=True).item()
            base_tables = cache.get("sequence_frame_table")
            if base_tables is not None and list(cache.get("sequences", [])) == bodyscene_sequences:
                base_by_seq = {
                    seq: self._records_to_frame_table(base_tables[idx])
                    for idx, seq in enumerate(bodyscene_sequences)
                }
                print(f"[{self.dataset_label}] Reusing frame cache from {base_cache_path}", flush=True)
                return [base_by_seq[seq] for seq in self.sequences]

        return [self._scan_sequence(seq) for seq in self.sequences]

    def _build_rgb_maps(self, rgb_dir):
        png_map = {}
        jpg_map = {}
        for name in sorted(os.listdir(rgb_dir)):
            path = osp.join(rgb_dir, name)
            if name.endswith(".png"):
                png_map[int(osp.splitext(name)[0])] = path
            elif name.endswith(".jpg") and name.startswith("frame_"):
                jpg_map[int(osp.splitext(name)[0].split("_", 1)[1])] = path
        return png_map, jpg_map

    def _build_index_map(self, directory, suffix):
        index_map = {}
        for name in sorted(os.listdir(directory)):
            if name.endswith(suffix):
                index_map[int(osp.splitext(name)[0])] = osp.join(directory, name)
        return index_map

    def _scan_sequence(self, seq):
        seq_root = osp.join(self.data_root, seq)
        rgb_dir = osp.join(seq_root, "rgb")
        cam_dir = osp.join(seq_root, "cam")
        depth_dir = osp.join(seq_root, "depth")

        png_map, jpg_map = self._build_rgb_maps(rgb_dir)
        cam_map = self._build_index_map(cam_dir, ".npz")
        depth_map = self._build_index_map(depth_dir, ".npy")
        rgb_ids = set(png_map.keys()) | set(jpg_map.keys())
        frame_ids = sorted(set(cam_map.keys()) & set(depth_map.keys()) & rgb_ids)

        records = {}
        for frame_id in frame_ids:
            if self.prefer_png and frame_id in png_map:
                rgb_path = png_map[frame_id]
            elif frame_id in jpg_map:
                rgb_path = jpg_map[frame_id]
            else:
                rgb_path = png_map[frame_id]
            records[frame_id] = (rgb_path, cam_map[frame_id], depth_map[frame_id])
        return records

    def _build_window_records(self):
        records = []
        for seq_idx, seq in enumerate(self.sequences):
            frame_table = self.sequence_frame_table[seq_idx]
            num_frames = int(self.motion_data[seq]["num_frames"])
            num_frames = min(num_frames, len(self.traj_feats.traj_feats["feats"][seq]))
            max_start = num_frames - self.uem_window
            if max_start < 0:
                continue
            available_ids = set(frame_table.keys())
            for start_idx in range(0, max_start + 1, 20):
                end_idx = start_idx + self.uem_window - 1
                if all(frame_id in available_ids for frame_id in range(start_idx, end_idx + 1)):
                    records.append((seq, start_idx, end_idx))
        return np.asarray(records, dtype=object)

    def __len__(self):
        return len(self.window_records)

    def convert_attributes(self):
        self.sequences = np.asarray(self.sequences, dtype=object)
        self.sequence_frame_table = np.asarray(self.sequence_frame_table, dtype=object)
        self.window_records = np.asarray(self.window_records, dtype=object)

    def _get_uem_motion(self, seq, start_idx, end_idx):
        key = (seq, int(start_idx), int(end_idx))
        cached = self._motion_cache.get(key)
        if cached is not None:
            return cached
        root_meta = self.traj_feats.get_rootpose_window(seq, int(start_idx) * 3, int(end_idx) * 3)
        motion = self.motion_builder.build_motion(
            self.motion_data[seq],
            int(start_idx),
            int(end_idx),
            root_pose=root_meta["canonical_pose_T"],
        )
        if motion.shape != (self.uem_window, 243):
            raise ValueError(f"Expected UEM motion shape {(self.uem_window, 243)}, got {tuple(motion.shape)} for {key}")
        self._motion_cache[key] = motion
        return motion

    def _get_uem_online_motion_inputs(self, seq, start_idx, end_idx):
        key = (seq, int(start_idx), int(end_idx))
        cached = self._online_motion_inputs_cache.get(key)
        if cached is not None:
            return cached
        inputs = self.motion_builder.build_online_motion_inputs(
            self.motion_data[seq],
            int(start_idx),
            int(end_idx),
        )
        if inputs["global_body_T"].shape != (self.uem_window, 22, 4, 4):
            raise ValueError(
                f"Expected global_body_T shape {(self.uem_window, 22, 4, 4)}, "
                f"got {tuple(inputs['global_body_T'].shape)} for {key}"
            )
        self._online_motion_inputs_cache[key] = inputs
        return inputs

    def _get_views(self, index, resolution, rng):
        seq, start_idx, end_idx = self.window_records[index]
        start_idx = int(start_idx)
        end_idx = int(end_idx)
        frame_table = self.sequence_frame_table[self.seq_to_index[str(seq)]]
        uem_motion = self._get_uem_motion(str(seq), start_idx, end_idx)
        uem_valid_frames = torch.ones(self.uem_window, dtype=torch.long)
        online_motion_inputs = None
        if self.return_uem_online_motion_inputs:
            online_motion_inputs = self._get_uem_online_motion_inputs(str(seq), start_idx, end_idx)

        self.this_views_info = dict(scene=str(seq), frame_ids=list(range(start_idx, end_idx + 1)))
        views = []
        for frame_id in range(start_idx, end_idx + 1):
            rgb_path, cam_path, depth_path = frame_table[frame_id]
            camera = np.load(cam_path)
            camera_pose = camera["pose"].astype(np.float32)
            camera_intrinsics = camera["intrinsics"].astype(np.float32)

            rgb_image = np.array(Image.open(rgb_path).convert("RGB"))
            depthmap = np.load(depth_path).astype(np.float32)
            invalid_mask = ~np.isfinite(depthmap)
            depthmap[invalid_mask] = 0.0

            rgb_image, depthmap, camera_intrinsics = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                camera_intrinsics.copy(),
                resolution,
                rng=rng,
                info=rgb_path,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    sparse_depth_mask=depthmap > 0,
                    camera_pose=camera_pose,
                    camera_intrinsics=camera_intrinsics.astype(np.float32),
                    dataset=self.dataset_label,
                    label=str(seq),
                    instance=f"{frame_id:06d}",
                    uem_motion=uem_motion,
                    uem_valid_frames=uem_valid_frames,
                    uem_seq_name=str(seq),
                    uem_start_idx=start_idx,
                    uem_end_idx=end_idx,
                )
            )
            if online_motion_inputs is not None:
                views[-1].update(
                    uem_body_global_T=online_motion_inputs["global_body_T"],
                    uem_left_hand_pca=online_motion_inputs["left_hand_pca"],
                    uem_right_hand_pca=online_motion_inputs["right_hand_pca"],
                    uem_foot_contacts=online_motion_inputs["foot_contacts"],
                    uem_betas=online_motion_inputs["betas"],
                )
        return views
