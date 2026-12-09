import os
import os.path as osp
import glob
import re
from typing import Optional
from omegaconf import DictConfig, ListConfig


def get_all_sequences(dataset_cfg: DictConfig, sort_by_seq_name: bool = True):
    if isinstance(dataset_cfg.ls_all_seqs, str):
        # if ls_all_seqs is a string, it is the root path of sequences
        seq_list = [d for d in os.listdir(dataset_cfg.ls_all_seqs) if osp.isdir(osp.join(dataset_cfg.ls_all_seqs, d))]
    elif isinstance(dataset_cfg.ls_all_seqs, ListConfig):
        # if ls_all_seqs is a ListConfig, it is the ListConfig of sequence names
        seq_list = dataset_cfg.ls_all_seqs
    else:
        raise ValueError(f"Unknown ls_all_seqs type: {type(dataset_cfg.ls_all_seqs)}, ls_all_seqs is {dataset_cfg.ls_all_seqs}, which should be a string or a ListConfig")
    return sorted(seq_list) if sort_by_seq_name else seq_list

def list_imgs_a_sequence(dataset_cfg: DictConfig, seq: Optional[str] = None):
    subdir = dataset_cfg.img.path.format(seq=seq)  # string include {seq}
    ext = dataset_cfg.img.ext
    filelist = sorted(glob.glob(f"{subdir}/*.{ext}"))
    return filelist

def list_depths_a_sequence(dataset_cfg: DictConfig, seq: Optional[str] = None):
    subdir = dataset_cfg.depth.path.format(seq=seq)  # string include {seq}
    ext = dataset_cfg.depth.ext
    filelist = sorted(glob.glob(f"{subdir}/*.{ext}"))
    return filelist


def load_sequence_frame_map(selection_file: Optional[str]):
    if selection_file is None:
        return None

    frame_map = {}
    with open(selection_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seq, frame_names = line.split("\t", 1)
            frame_map[seq] = [name.strip() for name in frame_names.split(",") if name.strip()]
    return frame_map


def load_sequence_list(selection_file: Optional[str]):
    if selection_file is None:
        return None

    seq_list = []
    with open(selection_file, "r", encoding="utf-8") as f:
        for line in f:
            seq = line.strip()
            if seq:
                seq_list.append(seq)
    return seq_list


def filter_sequence_list(all_seq_list, selected_seq_list):
    if selected_seq_list is None:
        return all_seq_list

    all_seq_set = set(all_seq_list)
    missing = [seq for seq in selected_seq_list if seq not in all_seq_set]
    if missing:
        raise ValueError(f"Selected sequences not found in dataset: {missing[:5]}")
    return [seq for seq in selected_seq_list if seq in all_seq_set]


def filter_sequence_files(filelist, seq: str, frame_map):
    if frame_map is None:
        return filelist
    if seq not in frame_map:
        raise ValueError(f"Sequence {seq} not found in frame selection file")

    wanted_names = frame_map[seq]
    file_dict = {osp.basename(path): path for path in filelist}
    stem_dict = {osp.splitext(osp.basename(path))[0]: path for path in filelist}
    missing = [name for name in wanted_names if name not in file_dict and osp.splitext(name)[0] not in stem_dict]
    if missing:
        raise ValueError(f"Missing selected frames for {seq}: {missing[:5]}")

    selected_files = []
    for name in wanted_names:
        if name in file_dict:
            selected_files.append(file_dict[name])
        else:
            selected_files.append(stem_dict[osp.splitext(name)[0]])
    return selected_files


def frame_name_to_index(frame_name: str):
    stem = osp.splitext(osp.basename(frame_name))[0]
    matched = re.search(r"(\d+)$", stem)
    if matched is None:
        raise ValueError(f"Cannot parse frame index from name: {frame_name}")
    return int(matched.group(1))


def get_sequence_frame_indices(seq: str, frame_map):
    if frame_map is None:
        return None
    if seq not in frame_map:
        raise ValueError(f"Sequence {seq} not found in frame selection file")
    return [frame_name_to_index(name) for name in frame_map[seq]]


def filter_trajectory_frames(traj, frame_indices):
    if frame_indices is None:
        return traj

    traj_tum, timestamps = traj
    traj_len = len(traj_tum)
    missing = [idx for idx in frame_indices if idx < 0 or idx >= traj_len]
    if missing:
        raise ValueError(f"Frame indices out of range: {missing[:5]}")

    selected_traj = traj_tum[frame_indices]
    selected_timestamps = timestamps[frame_indices]
    return selected_traj, selected_timestamps