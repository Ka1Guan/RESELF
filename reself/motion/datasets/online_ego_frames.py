import json
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from reself.motion.datasets.egoexo4d_utils import get_ego_aria_cam_name


class OnlineEgoFrameProvider:
    """On-demand frame loader for online VGGT conditioning."""

    def __init__(self, data_dir, split, image_size=518, bodyscene_dir=None):
        self.data_dir = data_dir
        self.split = split
        self.image_size = image_size
        self.bodyscene_dir = bodyscene_dir
        with open(f"{self.data_dir}/takes.json", "r") as f:
            metadata = json.load(f)
        self.metadata = {x["take_name"]: x for x in metadata}
        self._video_path_cache = {}
        self._frame_dir_cache = {}
        self._bodyscene_meta = self._scan_bodyscene()

    def _scan_bodyscene(self):
        """
        Scan BODYSCENE split and cache per-sequence media type and length.
        media_type:
          - png_seq: rgb/*.png
          - jpg_seq: rgb/*.jpg
          - missing: no usable rgb files
        """
        if self.bodyscene_dir is None:
            return {}
        split_dir = os.path.join(self.bodyscene_dir, self.split)
        if not os.path.isdir(split_dir):
            return {}

        meta = {}
        seq_dirs = [d for d in glob(os.path.join(split_dir, "*")) if os.path.isdir(d)]
        for seq_dir in seq_dirs:
            seq_name = os.path.basename(seq_dir)
            rgb_dir = os.path.join(seq_dir, "rgb")
            if not os.path.isdir(rgb_dir):
                continue
            png_files = sorted(glob(os.path.join(rgb_dir, "*.png")))
            jpg_files = sorted(glob(os.path.join(rgb_dir, "*.jpg")))
            if len(png_files) > 0:
                meta[seq_name] = {"media_type": "png_seq", "num_frames": len(png_files), "rgb_dir": rgb_dir}
            elif len(jpg_files) > 0:
                meta[seq_name] = {"media_type": "jpg_seq", "num_frames": len(jpg_files), "rgb_dir": rgb_dir}
            else:
                meta[seq_name] = {"media_type": "missing", "num_frames": 0, "rgb_dir": rgb_dir}
        return meta

    def has_bodyscene_sequence(self, seq_name):
        return seq_name in self._bodyscene_meta and self._bodyscene_meta[seq_name]["num_frames"] > 0

    def get_bodyscene_num_frames(self, seq_name):
        if seq_name not in self._bodyscene_meta:
            return None
        return self._bodyscene_meta[seq_name]["num_frames"]

    def _get_take_paths(self, take_name):
        if take_name in self._video_path_cache:
            return self._video_path_cache[take_name], self._frame_dir_cache[take_name]

        take = self.metadata[take_name]
        ego_cam = get_ego_aria_cam_name(take)
        rel_path = take["frame_aligned_videos"][ego_cam]["rgb"]["relative_path"]
        video_path = f"{self.data_dir}/{take['root_dir']}/{rel_path}"
        frame_dir = f"{self.data_dir}/ee4d_motion/{take_name}/{ego_cam}"
        self._video_path_cache[take_name] = video_path
        self._frame_dir_cache[take_name] = frame_dir
        return video_path, frame_dir

    def _load_from_extracted_jpgs(self, frame_dir, frame_idxs):
        imgs = []
        for fidx in frame_idxs:
            img_path = f"{frame_dir}/{fidx:06d}.jpg"
            if not os.path.exists(img_path):
                return None
            img = np.array(Image.open(img_path).convert("RGB")).astype(np.float32) / 255.0
            imgs.append(img)
        return np.stack(imgs, axis=0)

    def _load_from_bodyscene(self, seq_name, start_idx, end_idx):
        if self.bodyscene_dir is None:
            return None
        if seq_name not in self._bodyscene_meta:
            return None
        seq_meta = self._bodyscene_meta[seq_name]
        rgb_dir = seq_meta["rgb_dir"]
        media_type = seq_meta["media_type"]
        if media_type not in ["png_seq", "jpg_seq"]:
            return None

        # start_idx/end_idx are 30fps indices relative to sequence start.
        local_start = int(start_idx) // 3
        local_end = int(end_idx) // 3
        if local_end >= seq_meta["num_frames"]:
            return None
        imgs = []
        for i in range(local_start, local_end + 1):
            ext = ".png" if media_type == "png_seq" else ".jpg"
            img_path = os.path.join(rgb_dir, f"{i:06d}{ext}")
            if not os.path.exists(img_path):
                return None
            img = np.array(Image.open(img_path).convert("RGB")).astype(np.float32) / 255.0
            imgs.append(img)
        return np.stack(imgs, axis=0)

    def _load_from_video(self, video_path, frame_idxs):
        cap = cv2.VideoCapture(video_path)
        imgs = []
        for fidx in frame_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f"Failed to read frame {fidx} from {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            imgs.append(frame)
        cap.release()
        return np.stack(imgs, axis=0)

    def get_frames(self, seq_name, start_idx, end_idx):
        """
        Args:
            seq_name: <take>___<st30>___<en30>
            start_idx, end_idx: segment-relative frame indices in 30fps numbering.
        Returns:
            frames: T x 3 x H x W (resized to image_size)
            valid: T
        """
        bodyscene_np = self._load_from_bodyscene(seq_name, start_idx, end_idx)
        if bodyscene_np is not None:
            frames = torch.from_numpy(bodyscene_np).permute(0, 3, 1, 2).float()
            if frames.shape[-2] != self.image_size or frames.shape[-1] != self.image_size:
                frames = F.interpolate(
                    frames, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
                )
            valid = torch.ones(frames.shape[0], dtype=torch.long)
            return frames, valid
        if self.bodyscene_dir is not None:
            raise RuntimeError(
                f"BODYSCENE frames missing for seq={seq_name}, split={self.split}, "
                f"start_idx={start_idx}, end_idx={end_idx}. "
                "Please verify sequence alignment or frame completeness."
            )

        take_name, seq_st, _ = seq_name.split("___")
        abs_start = int(start_idx) + int(seq_st)
        abs_end = int(end_idx) + int(seq_st)
        frame_idxs = list(range(abs_start, abs_end + 1, 3))

        video_path, frame_dir = self._get_take_paths(take_name)
        frames_np = None
        if os.path.isdir(frame_dir):
            frames_np = self._load_from_extracted_jpgs(frame_dir, frame_idxs)
        if frames_np is None:
            frames_np = self._load_from_video(video_path, frame_idxs)

        frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float()
        if frames.shape[-2] != self.image_size or frames.shape[-1] != self.image_size:
            frames = F.interpolate(frames, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        valid = torch.ones(frames.shape[0], dtype=torch.long)
        return frames, valid
