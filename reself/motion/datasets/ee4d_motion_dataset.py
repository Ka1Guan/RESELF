import os
import numpy as np
import torch
import copy
import pytorch_lightning as pl
from tqdm.auto import tqdm

import reself.motion.utils.rotation_conversions as rc

from loguru import logger
from torch.utils.data import Dataset, DataLoader

from reself.paths import motion_data_path, motion_file_path
from reself.motion.datasets.canonicalization import (
    get_a_canonicalized_segment,
    get_a_canonicalized_segment_pi3,
    rot_trans_to_matrix,
    rotation_to_make_this_forward_batch,
)
from reself.motion.datasets.representation_utils import (
    pi3_camtraj_to_traj_repre,
    repre_to_full_sequence,
    saved_sequence_to_repre,
)
from reself.motion.datasets.smpl_utils import get_smpl, evaluate_smpl
from reself.motion.utils.torch_utils import careful_collate_fn
from reself.motion.datasets.feats import PI3_ROOTPOSE_TRAJ_FEAT_TYPES, ImageFeats, TrajectoryFeats, resolve_traj_feat_path


class EE4D_Motion_Dataset(Dataset):
    def __init__(
        self,
        *,
        data_dir,
        split,
        repre_type,
        cond_traj,
        cond_img_feat,
        cond_betas,
        window,
        img_feat_type,
        traj_feat_type=None,
        online_image_size=518,
        bodyscene_dir=None,
        do_normalization=True,
        stats_filename=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.cond_img_feat = cond_img_feat
        self.cond_traj = cond_traj
        self.repre_type = repre_type
        self.img_feat_type = img_feat_type
        self.traj_feat_type = traj_feat_type
        self.online_image_size = online_image_size
        self.bodyscene_dir = bodyscene_dir
        self.stats_filename = stats_filename
        self.cond_betas = cond_betas
        self.dataset_name = "ee4d"
        self.pi3_root_driven_repre = self.repre_type == "pi3_localroot_beta"
        self.pi3_camframe_rootpose_types = list(PI3_ROOTPOSE_TRAJ_FEAT_TYPES)
        if self.cond_betas:
            logger.warning("Conditioning on betas.")
        assert self.split in ["train", "val"]
        assert self.img_feat_type in [
            "clip_all",
            "egovideo",
            "dinov2",
            "dinov2_reg",
            "vggt_online",
            "vggt_offline",
            "vggt_imgreg",
            "pi3_imgreg",
            "pi3_regtokens",
            "dinov2_offline",
        ]

        if not self.cond_traj:
            logger.warning("NOT USING TRAJ AS CONDITION.")
        elif self.traj_feat_type is not None:
            logger.warning(f"Using trajectory features from {self.traj_feat_type} instead of GT trajectory.")
        if self.pi3_root_driven_repre:
            if not self.cond_traj:
                raise ValueError(
                    f"{self.repre_type} requires cond_traj=True. "
                    f"Got cond_traj={self.cond_traj}."
                )
            if self.traj_feat_type is not None and self.traj_feat_type not in self.pi3_camframe_rootpose_types:
                raise ValueError(
                    f"{self.repre_type} only supports traj_feat_type in {self.pi3_camframe_rootpose_types} or None. "
                    f"Got traj_feat_type={self.traj_feat_type}."
                )

        self.window = window
        self.segment_stride = 20
        self.do_normalization = do_normalization
        if not self.do_normalization:
            logger.warning("NOT NORMALIZING. PLEASE CHECK.")

        self.online_ego_frames = None
        self.img_feats = None
        self.traj_feats = None
        if self.cond_img_feat:
            if self.img_feat_type == "vggt_online":
                from reself.motion.datasets.online_ego_frames import OnlineEgoFrameProvider

                self.online_ego_frames = OnlineEgoFrameProvider(
                    self.data_dir,
                    split=self.split,
                    image_size=self.online_image_size,
                    bodyscene_dir=self.bodyscene_dir,
                )
            else:
                self.img_feats = ImageFeats(self.data_dir, self.split, self.img_feat_type)
        if self.cond_traj and self.traj_feat_type is not None:
            resolved_traj_path = resolve_traj_feat_path(self.data_dir, self.split, self.traj_feat_type)
            if os.path.exists(resolved_traj_path):
                self.traj_feats = TrajectoryFeats(self.data_dir, self.split, self.traj_feat_type)
            elif self.pi3_root_driven_repre and self.split == "train":
                logger.warning(
                    f"Trajectory features {resolved_traj_path} are missing for split={self.split}. "
                    "Falling back to GT canonical root conditioning."
                )
            else:
                raise FileNotFoundError(
                    f"Trajectory features not found for traj_feat_type={self.traj_feat_type}, split={self.split}: "
                    f"{resolved_traj_path}"
                )

        # Load SMPL
        self.smpl = get_smpl()

        self.load_motion_data()
        self.load_statistics()

    def load_motion_data(self):
        processed_path = f"{motion_data_path(self.data_dir)}/ee_{self.split}.pt"

        logger.info(f"Loading {processed_path}.")
        self.motion_data = torch.load(processed_path, weights_only=False)

        self.seq_names = list(self.motion_data.keys())
        logger.info(f"Loaded {len(self.motion_data)} sequences.")

        if self.online_ego_frames is not None and self.bodyscene_dir is not None:
            aligned_seq_names = [s for s in self.seq_names if self.online_ego_frames.has_bodyscene_sequence(s)]
            dropped = len(self.seq_names) - len(aligned_seq_names)
            if dropped > 0:
                logger.warning(
                    f"Dropping {dropped} sequences not found in BODYSCENE split {self.split}."
                )
            self.seq_names = aligned_seq_names
        if self.img_feats is not None and self.img_feat_type in [
            "vggt_offline",
            "vggt_imgreg",
            "pi3_imgreg",
            "pi3_regtokens",
            "dinov2_offline",
        ]:
            feat_seq_names = self.img_feats.get_available_seq_names()
            aligned_seq_names = [s for s in self.seq_names if s in feat_seq_names]
            dropped = len(self.seq_names) - len(aligned_seq_names)
            if dropped > 0:
                logger.warning(
                    f"Dropping {dropped} sequences without offline features ({self.img_feat_type}) in split {self.split}."
                )
            self.seq_names = aligned_seq_names
        if self.traj_feats is not None:
            traj_feat_seq_names = self.traj_feats.get_available_seq_names()
            aligned_seq_names = [s for s in self.seq_names if s in traj_feat_seq_names]
            dropped = len(self.seq_names) - len(aligned_seq_names)
            if dropped > 0:
                logger.warning(
                    f"Dropping {dropped} sequences without trajectory features ({self.traj_feat_type}) in split {self.split}."
                )
            self.seq_names = aligned_seq_names

        # Create a mapping from index to (seq_idx, frame_idx)
        # We use a stride of 20 frames to create segments.
        self.idx_to_sidx_fidx = []
        self.seq_effective_num_frames = {}
        for seq_idx, seq_name in enumerate(self.seq_names):
            T = self.motion_data[seq_name]["num_frames"]
            if self.online_ego_frames is not None and self.bodyscene_dir is not None:
                bodyscene_T = self.online_ego_frames.get_bodyscene_num_frames(seq_name)
                if bodyscene_T is not None:
                    T = min(T, bodyscene_T)
            if self.img_feats is not None and self.img_feat_type in [
                "vggt_offline",
                "vggt_imgreg",
                "pi3_imgreg",
                "pi3_regtokens",
                "dinov2_offline",
            ]:
                feat_T = len(self.img_feats.ego_img_feats["feats"][seq_name])
                T = min(T, int(feat_T))
            if self.traj_feats is not None:
                traj_feat_T = len(self.traj_feats.traj_feats["feats"][seq_name])
                T = min(T, int(traj_feat_T))
            self.seq_effective_num_frames[seq_name] = int(T)
            for fidx in range(0, T - self.segment_stride, self.segment_stride):
                self.idx_to_sidx_fidx.append((seq_idx, fidx))
        self.idx_to_sidx_fidx = np.array(self.idx_to_sidx_fidx).astype(int)

    def load_statistics(self):
        if not self.do_normalization:
            return
        stats_filename = self.stats_filename or f"{self.repre_type}_ee_train_stats.pt"
        logger.warning(f"Loading stats from {stats_filename}.")
        stats_path = os.environ.get("MOTION_STATS") or os.environ.get("UEM_STATS") or motion_file_path(self.data_dir, stats_filename)
        self.stats = torch.load(stats_path, weights_only=False)
        clean_it = lambda x: torch.where(x.abs() < 1e-8, torch.ones_like(x), x)
        self.stats["traj_std"] = clean_it(self.stats["traj_std"])
        self.stats["motion_std"] = clean_it(self.stats["motion_std"])

    def __len__(self):
        return len(self.idx_to_sidx_fidx)

    def normalize(self, a, k):
        if not self.do_normalization:
            return a
        na = (a - self.stats[k + "_mean"]) / (self.stats[k + "_std"] + 1e-6)
        return na

    def denormalize(self, a, k):
        if not self.do_normalization:
            return a
        na = a * (self.stats[k + "_std"] + 1e-6) + self.stats[k + "_mean"]
        return na

    def convert_camtraj_to_traj_condition(self, camtraj, floor_height):
        if self.repre_type in ["v1", "v1_beta"]:
            traj = camtraj.clone()
            traj[:, 6:9] = traj[:, 6:9] - traj.new_tensor([0.0, 0.0, float(floor_height)])
            return self.normalize(traj, "traj")

        if self.repre_type not in ["v4", "v4_beta", "v5_beta"]:
            raise ValueError(f"Offline camtraj features are not supported for representation {self.repre_type}")

        aria_traj_T = torch.eye(4, device=camtraj.device, dtype=camtraj.dtype)[None].repeat(camtraj.shape[0], 1, 1)
        aria_traj_T[:, :3, :3] = rc.rotation_6d_to_matrix(camtraj[:, :6])
        aria_traj_T[:, :3, 3] = camtraj[:, 6:9]
        aria_traj_T[:, :3, 3] = aria_traj_T[:, :3, 3] - camtraj.new_tensor([0.0, 0.0, float(floor_height)])

        aria_tsfm_rot = rotation_to_make_this_forward_batch(aria_traj_T[:, :3, :3])
        aria_tsfm_trans = aria_traj_T[:, :3, 3] * camtraj.new_tensor([-1.0, -1.0, 0.0])
        aria_tsfm_trans = (aria_tsfm_rot @ aria_tsfm_trans[..., None])[..., 0]
        aria_tsfm_T = rot_trans_to_matrix(aria_tsfm_rot, aria_tsfm_trans)
        aria_local_T = aria_tsfm_T @ aria_traj_T

        aria_invtsfm_T = aria_tsfm_T.inverse()
        delta_aria_invtsfm_T = aria_invtsfm_T[:-1].inverse() @ aria_invtsfm_T[1:]
        delta_aria_invtsfm_T = torch.cat([aria_invtsfm_T[:1], delta_aria_invtsfm_T], dim=0)

        aria_local_rottrans = torch.cat(
            [rc.matrix_to_rotation_6d(aria_local_T[:, :3, :3]), aria_local_T[:, :3, 3]], dim=1
        )
        delta_aria_invtsfm_rottrans = torch.cat(
            [rc.matrix_to_rotation_6d(delta_aria_invtsfm_T[:, :3, :3]), delta_aria_invtsfm_T[:, :3, 3]], dim=1
        )
        traj = torch.cat([aria_local_rottrans, delta_aria_invtsfm_rottrans], dim=1)
        return self.normalize(traj, "traj")

    def convert_pi3_camframe_rootpose_to_traj_condition(self, camtraj):
        if self.repre_type != "pi3_localroot_beta":
            raise ValueError(f"pi3_camframe_rootpose is not supported for representation {self.repre_type}")
        traj = pi3_camtraj_to_traj_repre(camtraj)
        return self.normalize(traj, "traj")

    def pad_to_window(self, ret):
        valid_frames = torch.ones(self.window).long()
        T = ret["misc"]["motion"].shape[0]
        if T != self.window:
            valid_frames[T:] = 0  # mark invalid frames
            pad_fn = lambda x: torch.cat([x, torch.zeros(self.window - T, *x.shape[1:], dtype=x.dtype)], dim=0)

            if "traj" in ret["y"]:
                ret["y"]["traj"] = pad_fn(ret["y"]["traj"])
            if "img_embs" in ret["y"]:
                ret["y"]["img_embs"] = pad_fn(ret["y"]["img_embs"])
                ret["y"]["valid_img_embs"] = pad_fn(ret["y"]["valid_img_embs"])
            if "ego_rgb" in ret["misc"]:
                ret["misc"]["ego_rgb"] = pad_fn(ret["misc"]["ego_rgb"])
            if "traj" in ret["misc"]:
                ret["misc"]["traj"] = pad_fn(ret["misc"]["traj"])
            if "motion" in ret["misc"]:
                ret["misc"]["motion"] = pad_fn(ret["misc"]["motion"])

        ret["y"]["valid_frames"] = valid_frames  # determines the number of frames
        return ret

    def __getitem__(self, idx):
        sidx, st = self.idx_to_sidx_fidx[idx]
        seq_name = self.seq_names[sidx]
        return self.get_from_seq_and_st(seq_name, st, idx)

    def get_from_seq_and_st(self, seq_name, st, idx):
        seq_num_frames = self.seq_effective_num_frames.get(seq_name, self.motion_data[seq_name]["num_frames"])
        en = min(st + self.window - 1, seq_num_frames - 1)
        floor_height = self.motion_data[seq_name]["floor_height"]
        # logger.warning(f"Sequence: {seq_name}, start index: {st}, end index: {en}")

        if self.repre_type == "pi3_localroot_beta":
            segment_data = get_a_canonicalized_segment_pi3(
                self.motion_data[seq_name]["smpl_params"],
                self.motion_data[seq_name]["aria_traj"],
                self.motion_data[seq_name]["kp3d"],
                self.smpl,
                st,
                en,
                floor_height,
            )
        else:
            segment_data = get_a_canonicalized_segment(
                self.motion_data[seq_name]["smpl_params"],
                self.motion_data[seq_name]["aria_traj"],
                self.motion_data[seq_name]["kp3d"],
                self.smpl,
                st,
                en,
            )

        saved_kwargs = {}
        if self.repre_type == "pi3_localroot_beta":
            saved_kwargs["foot_contacts"] = segment_data.get("foot_contacts")

        cond_root_meta = None
        cond_root_pose = None
        cond_traj = traj = None
        if self.cond_traj and self.traj_feats is not None:
            if self.traj_feat_type in self.pi3_camframe_rootpose_types:
                cond_root_meta = self.traj_feats.get_rootpose_window(
                    seq_name,
                    segment_data["start_idx"],
                    segment_data["end_idx"],
                )
                cond_root_pose = cond_root_meta["canonical_pose9d"]
            else:
                cond_root_pose, _ = self.traj_feats.get_traj_feats(
                    seq_name, segment_data["start_idx"], segment_data["end_idx"]
                )
        elif self.cond_traj and self.pi3_root_driven_repre:
            cond_root_pose = segment_data["can_aria_traj"].clone()

        if self.repre_type == "pi3_localroot_beta":
            assert cond_root_pose is not None
            motion, traj = saved_sequence_to_repre(
                self.repre_type,
                cond_root_pose,
                segment_data["can_smpl_params"],
                segment_data["can_kp3d"],
                floor_height,
                self.smpl,
                **saved_kwargs,
            )
            motion = self.normalize(motion, "motion")
            traj = self.normalize(traj, "traj")
            cond_traj = traj.clone()
        else:
            motion, traj = saved_sequence_to_repre(
                self.repre_type,
                segment_data["can_aria_traj"],
                segment_data["can_smpl_params"],
                segment_data["can_kp3d"],
                floor_height,
                self.smpl,
                **saved_kwargs,
            )
            motion = self.normalize(motion, "motion")
            traj = self.normalize(traj, "traj")
            cond_traj = traj

        if self.cond_img_feat:
            if self.img_feat_type == "vggt_online":
                ego_rgb, valid_img_embs = self.online_ego_frames.get_frames(
                    seq_name, segment_data["start_idx"], segment_data["end_idx"]
                )
                img_embs = torch.zeros(ego_rgb.shape[0], 1, dtype=torch.float32)
            else:
                img_embs, valid_img_embs = self.img_feats.get_img_feats(
                    seq_name, segment_data["start_idx"], segment_data["end_idx"]
                )  # T x 768
        if self.cond_traj and self.traj_feats is not None and self.repre_type != "pi3_localroot_beta":
            cond_traj = cond_root_pose
            if self.traj_feat_type in ["vggt_camtraj", "pi3_camtraj"]:
                cond_traj = self.convert_camtraj_to_traj_condition(cond_traj, floor_height)
            if self.traj_feat_type in self.pi3_camframe_rootpose_types:
                cond_traj = self.convert_pi3_camframe_rootpose_to_traj_condition(cond_traj)

        if self.cond_betas:
            betas = segment_data["can_smpl_params"]["betas"][:1].view(10)

        ret = {}
        ret["y"] = {}  # holds conditioning inputs
        ret["pred"] = {}  # holds predicted outputs
        if self.cond_traj:
            ret["y"]["traj"] = cond_traj
        if self.cond_img_feat:
            ret["y"]["img_embs"] = img_embs
            ret["y"]["valid_img_embs"] = valid_img_embs

        if self.cond_betas:
            ret["y"]["betas"] = betas
        ret["misc"] = {  # holds ground truth and other metadata
            "seq_name": seq_name,
            "start_idx": segment_data["start_idx"],
            "end_idx": segment_data["end_idx"],
            "idx": idx,
            "dataset": self.dataset_name,
            "traj": traj,
            "motion": motion,
        }
        if cond_root_meta is not None and cond_root_meta["canonical_to_raw_T"] is not None:
            ret["misc"]["canonical_to_raw_T"] = cond_root_meta["canonical_to_raw_T"]
        if self.cond_img_feat and self.img_feat_type == "vggt_online":
            ret["misc"]["ego_rgb"] = ego_rgb
        ret = self.pad_to_window(ret)
        return ret

    def ret_to_full_sequence(self, ret):
        is_batch = True
        if not isinstance(ret["misc"]["seq_name"], list):
            ret = careful_collate_fn([ret])
            is_batch = False

        mdata = {
            "aria_traj_T": [],
            "smpl_params_full": [],
            "kp3d": [],
            "verts": [],
            "full_pose": [],
        }

        assert "motion" not in ret and "traj" not in ret

        for i in range(len(ret["misc"]["seq_name"])):
            vf = ret["y"]["valid_frames"][i].bool()  # T_window
            # If prediction is available, use it. Otherwise, use ground truth.
            motion = ret["pred"]["motion"] if "motion" in ret["pred"] else ret["misc"]["motion"]
            traj = ret["pred"]["traj"] if "traj" in ret["pred"] else ret["misc"]["traj"]
            motion = self.denormalize(motion[i][vf], "motion")
            traj = self.denormalize(traj[i][vf], "traj")

            seq_name = ret["misc"]["seq_name"][i]

            betas = self.motion_data[seq_name]["smpl_params"]["betas"]  # 1 x 10
            body_root_offset = self.motion_data[seq_name]["body_root_offset"]
            aria_traj_T, smpl_params_full, _ = repre_to_full_sequence(
                self.repre_type, motion, traj, self.smpl, betas, body_root_offset
            )
            kp3d, verts, full_pose = evaluate_smpl(self.smpl, smpl_params_full)

            mdata["aria_traj_T"].append(aria_traj_T)
            mdata["smpl_params_full"].append(smpl_params_full)
            mdata["kp3d"].append(kp3d)
            mdata["verts"].append(verts)
            mdata["full_pose"].append(full_pose)

        return mdata if is_batch else {k: v[0] for k, v in mdata.items()}

    def process_sample_for_task(self, ret, task):
        if task == "recon":
            return ret
        if task == "gen":
            ret = copy.deepcopy(ret)
            ret["y"]["traj_mask"] = torch.ones(self.window).long()  # T
            ret["y"]["img_mask"] = torch.ones(self.window).long()  # T
            ret["y"]["img_mask"][0] = 0  # first frame is visible, everything else is masked out.
            ret["y"]["valid_frames"] = torch.ones_like(ret["y"]["valid_frames"])  # generate full T frames
            return ret
        if task in ["fore"]:
            ret = copy.deepcopy(ret)
            ret["y"]["traj_mask"] = torch.ones(self.window).long()  # T
            ret["y"]["img_mask"] = torch.ones(self.window).long()  # T

            avail = min(self.window // 4, ret["y"]["valid_frames"].sum())
            ret["y"]["traj_mask"][:avail] = 0  # 20 frames are visible
            ret["y"]["img_mask"][:avail] = 0  # 20 frames are visible
            ret["y"]["valid_frames"] = torch.ones_like(ret["y"]["valid_frames"])  # generate full T frames

            return ret


class EE4D_Motion_DataModule(pl.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str):
        assert stage in ["fit", "validate", "test", "predict", "train", "val"]
        kwargs = dict(
            data_dir=self.cfg.DATA.DATA_DIR,
            repre_type=self.cfg.DATA.REPRE_TYPE,
            cond_img_feat=self.cfg.DATA.COND_IMG_FEAT,
            cond_traj=self.cfg.DATA.COND_TRAJ,
            window=self.cfg.DATA.WINDOW,
            img_feat_type=self.cfg.DATA.IMG_FEAT_TYPE,
            traj_feat_type=self.cfg.DATA.TRAJ_FEAT_TYPE,
            online_image_size=self.cfg.MODEL.VGGT_IMAGE_SIZE,
            bodyscene_dir=self.cfg.DATA.BODYSCENE_DIR,
            cond_betas=self.cfg.DATA.COND_BETAS,
            stats_filename=self.cfg.DATA.STATS_FILENAME,
        )
        dataset_name = self.cfg.DATA.DATASET_NAME
        assert dataset_name in ["ee4d"]

        if stage in ["fit", "train"]:
            self.train_dataset = EE4D_Motion_Dataset(split="train", **kwargs)
            logger.info(f"Train dataset: {len(self.train_dataset)}")

        self.val_dataset = EE4D_Motion_Dataset(split="val", **kwargs)
        logger.info(f"Val dataset: {len(self.val_dataset)}")

    def val_dataloader(self, shuffle=False):
        loader_kwargs = dict(
            batch_size=self.cfg.DATA.BATCH_SIZE,
            num_workers=self.cfg.DATA.NUM_WORKERS,
            shuffle=shuffle,
            collate_fn=careful_collate_fn,
            pin_memory=self.cfg.DATA.PIN_MEMORY,
        )
        if self.cfg.DATA.NUM_WORKERS > 0:
            loader_kwargs["persistent_workers"] = self.cfg.DATA.PERSISTENT_WORKERS
            loader_kwargs["prefetch_factor"] = self.cfg.DATA.PREFETCH_FACTOR
        return DataLoader(self.val_dataset, **loader_kwargs)

    def train_dataloader(self):
        loader_kwargs = dict(
            batch_size=self.cfg.DATA.BATCH_SIZE,
            num_workers=self.cfg.DATA.NUM_WORKERS,
            shuffle=True,
            collate_fn=careful_collate_fn,
            pin_memory=self.cfg.DATA.PIN_MEMORY,
        )
        if self.cfg.DATA.NUM_WORKERS > 0:
            loader_kwargs["persistent_workers"] = self.cfg.DATA.PERSISTENT_WORKERS
            loader_kwargs["prefetch_factor"] = self.cfg.DATA.PREFETCH_FACTOR
        return DataLoader(self.train_dataset, **loader_kwargs)
