
import os
import os.path as osp
from hashlib import sha256
import numpy as np
from PIL import Image

from reself.training.datasets.base.base_dataset import BaseDataset
from reself.training.datasets.base.transforms import lanczos


class EE4DDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        split=None,
        verbose=False,
        max_distance=96,
        prefer_png=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.dataset_label = 'EE4D'
        self.verbose = verbose
        self.max_distance = max_distance
        self.prefer_png = prefer_png

        split_name = split
        if split_name is None:
            split_name = 'train' if self.mode == 'train' else 'val'
        self.split = split_name
        self.data_root = osp.join(data_root, split_name)

        self.sequences = sorted([
            seq for seq in os.listdir(self.data_root)
            if osp.isdir(osp.join(self.data_root, seq))
        ])
        data_id = sha256(osp.realpath(self.data_root).encode()).hexdigest()[:12]
        cache_path = osp.join('data', 'dataset_cache', f'ee4d_{self.split}_{data_id}_frames.npy')
        cache = np.load(cache_path, allow_pickle=True).item() if osp.exists(cache_path) else {}
        if list(cache.get('sequences', [])) == self.sequences:
            self.sequence_frame_table = cache['sequence_frame_table']
        else:
            self.sequence_frame_table = [self._scan_sequence(seq) for seq in self.sequences]
            os.makedirs(osp.dirname(cache_path), exist_ok=True)
            np.save(cache_path, {'sequences': self.sequences, 'sequence_frame_table': self.sequence_frame_table}, allow_pickle=True)

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences: {self.sequences[:10]}')
        print(f'[{self.dataset_label}] Found {len(self.sequences)} sequences in {self.data_root}', flush=True)

    def _build_rgb_maps(self, rgb_dir):
        png_map = {}
        jpg_map = {}
        for name in sorted(os.listdir(rgb_dir)):
            path = osp.join(rgb_dir, name)
            if name.endswith('.png'):
                frame_id = int(osp.splitext(name)[0])
                png_map[frame_id] = path
            elif name.endswith('.jpg') and name.startswith('frame_'):
                frame_id = int(osp.splitext(name)[0].split('_', 1)[1])
                jpg_map[frame_id] = path
        return png_map, jpg_map

    def _build_index_map(self, directory, suffix):
        index_map = {}
        for name in sorted(os.listdir(directory)):
            if name.endswith(suffix):
                frame_id = int(osp.splitext(name)[0])
                index_map[frame_id] = osp.join(directory, name)
        return index_map

    def _scan_sequence(self, seq):
        seq_root = osp.join(self.data_root, seq)
        rgb_dir = osp.join(seq_root, 'rgb')
        cam_dir = osp.join(seq_root, 'cam')
        depth_dir = osp.join(seq_root, 'depth')

        png_map, jpg_map = self._build_rgb_maps(rgb_dir)
        cam_map = self._build_index_map(cam_dir, '.npz')
        depth_map = self._build_index_map(depth_dir, '.npy')

        rgb_ids = set(png_map.keys()) | set(jpg_map.keys())
        frame_ids = sorted(set(cam_map.keys()) & set(depth_map.keys()) & rgb_ids)
        records = []
        for frame_id in frame_ids:
            if self.prefer_png and frame_id in png_map:
                rgb_path = png_map[frame_id]
            elif frame_id in jpg_map:
                rgb_path = jpg_map[frame_id]
            else:
                rgb_path = png_map[frame_id]
            records.append((frame_id, rgb_path, cam_map[frame_id], depth_map[frame_id]))
        return records

    def __len__(self):
        return len(self.sequences)

    def convert_attributes(self):
        self.sequences = np.asarray(self.sequences)
        self.sequence_frame_table = np.asarray(self.sequence_frame_table, dtype=object)

    def _sample_positions(self, num_frames, rng):
        if num_frames <= self.frame_num:
            return sorted(rng.choice(np.arange(num_frames), size=self.frame_num, replace=True).tolist())

        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            return sorted(rng.choice(np.arange(num_frames), size=self.frame_num, replace=False).tolist())

        ref_pos = int(rng.integers(0, num_frames))
        half_window = max(4, int(self.max_distance / 8 * self.frame_num))
        start = max(0, ref_pos - half_window)
        end = min(num_frames - 1, ref_pos + half_window)
        pool = np.arange(start, end + 1)

        if len(pool) < self.frame_num:
            return sorted(rng.choice(pool, size=self.frame_num, replace=True).tolist())

        if rng.random() < 0.5:
            extra = rng.choice(pool, size=self.frame_num - 1, replace=False).tolist()
            positions = [ref_pos, *extra]
            return sorted(positions[:self.frame_num])

        pool_sorted = sorted(pool.tolist())
        strata = np.array_split(pool_sorted, self.frame_num)
        positions = []
        for stratum in strata:
            if len(stratum) == 0:
                continue
            positions.append(int(rng.choice(stratum)))
        if len(positions) < self.frame_num:
            extra = rng.choice(pool, size=self.frame_num - len(positions), replace=False).tolist()
            positions.extend(extra)
        return sorted(positions[:self.frame_num])

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        frame_records = list(self.sequence_frame_table[index])
        if len(frame_records) == 0:
            raise ValueError(f'No valid frames found for {scene}')

        positions = self._sample_positions(len(frame_records), rng)
        records = [frame_records[pos] for pos in positions]

        self.this_views_info = dict(
            scene=scene,
            frame_ids=[record[0] for record in records],
        )

        views = []
        for frame_id, rgb_path, cam_path, depth_path in records:
            camera = np.load(cam_path)
            camera_pose = camera['pose'].astype(np.float32)
            camera_intrinsics = camera['intrinsics'].astype(np.float32)

            rgb_image = np.array(Image.open(rgb_path).convert('RGB'))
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

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                sparse_depth_mask=depthmap > 0,
                camera_pose=camera_pose,
                camera_intrinsics=camera_intrinsics.astype(np.float32),
                dataset=self.dataset_label,
                label=scene,
                instance=f'{frame_id:06d}',
            ))

        return views
