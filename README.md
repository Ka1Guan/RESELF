<div align="center">

# [AAAI 2027] Seeing the World and the Self from Egocentric Video

RESELF: REconstructing the Scene and the sELF.

Kai Guan<sup>1,2,&#42;</sup>, Minchao Jiang<sup>2,&#42;</sup>, Liruichen Wang<sup>2</sup>, [Wentao Zhu](https://wentao.live/about.html)<sup>2,†</sup>, [Lei Zhang](https://www4.comp.polyu.edu.hk/~cslzhang/)<sup>1,†</sup>

<sup>1</sup>The Hong Kong Polytechnic University &nbsp;&nbsp; <sup>2</sup>Eastern Institute of Technology, Ningbo  
<sup>&#42;</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding authors

<p align="center">
  <a href="https://ka1guan.github.io/RESELF">
    <img src="https://img.shields.io/badge/Project-Website-555?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Website"/>
  </a>
  &nbsp;
  <a href="https://arxiv.org/abs/2609.01276">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/KaiGuan/RESELF">
    <img src="https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face"/>
  </a>
</p>

</div>

RESELF is a project for joint metric scene reconstruction and full-body motion estimation from monocular egocentric video.


## 📌 TODO

- ✅ Release the test code
- ✅ Release the training code
- ✅ Release the dataset

## 🎬 Overview

RESELF jointly reconstructs metric scene geometry and the wearer's full-body motion from monocular egocentric video. The pipeline follows three steps:

- Metric geometry: reconstruct the surrounding scene and camera trajectory in a shared metric frame.
- Conditioned motion: predict full-body motion conditioned on the recovered geometry.
- Kinematic feedback: refine pose and camera consistency with closed-loop feedback.

![Method figure](assets/fig_inference.png)

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/Ka1Guan/RESELF.git
cd RESELF

conda create -n reself python=3.11 -y
conda activate reself

pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
```

### 2. Download model weights

The three stage checkpoints are available on [Hugging Face](https://huggingface.co/KaiGuan/RESELF). When you run the WebGL demo for the first time, it automatically downloads the Stage 3 checkpoint and caches it locally. To download all checkpoints for stage-wise evaluation, run:

```bash
hf download KaiGuan/RESELF --local-dir model_weights
```

Body reconstruction also requires the **SMPL-X Neutral model in NPZ format**. Register and download the SMPL-X model package from the [official SMPL-X website](https://smpl-x.is.tue.mpg.de/). Extract `SMPLX_NEUTRAL.npz` and place it at `assets/smplx/SMPLX_NEUTRAL.npz`:

```bash
mkdir -p assets/smplx
cp /path/to/SMPLX_NEUTRAL.npz assets/smplx/
```

### 3. Run with Demo

```bash
python -m reself.visualization.demo \
  --video assets/demo_videos/cooking.mp4 \
  --smpl-root assets
```

## 📂 Dataset

EE4D-JSM (Joint Scene and Motion) supports joint reconstruction of the surrounding scene, camera trajectory, and wearer's full-body motion from monocular egocentric video. It aligns SMPL-X motion segments from [EE4D-Motion](https://github.com/chaitanya100100/UniEgoMotion/blob/main/DATASET.md) with [EgoExo4D](https://docs.ego-exo4d-data.org/download/) RGB video, Project Aria camera trajectories, and sparse metric depth derived from SLAM point clouds. The dataset contains over 22,000 segments across 18 activities and more than 70 scenes, following the official EgoExo4D splits.

### Build EE4D-JSM

Run the builder with the [EgoExo4D downloads](https://docs.ego-exo4d-data.org/download/) and the [EE4D-Motion downloads](https://github.com/chaitanya100100/UniEgoMotion/blob/main/DATASET.md)

```bash
python -m reself.datasets.build_ee4d_jsm \
  --egoexo-root /path/to/EgoExo4D \
  --motion-root /path/to/ee4d_motion_uniegomotion \
  --output data/EE4D-JSM \
  --workers 1
```

Increase `--workers` to process multiple takes in parallel. We exclude segments with poor point-cloud coverage. The builder applies these exclusions automatically. To skip additional segments, pass `--exclude-list exclusions.txt` with one segment name per line. [Default exclusion list](reself/datasets/ee4d_jsm_exclude.txt). The processed EE4D-JSM data has the following structure.

```text
data/EE4D-JSM/
├── train/
│   └── <segment>/
│       ├── rgb/000000.png
│       ├── depth/000000.npy
│       ├── cam/000000.npz
│       └── camera/info_00000.json
└── val/                         # Same layout as train/
```

Set the data paths for training and testing. Run the commands below from the repository root.

```bash
export RESELF_ROOT="$PWD"
export EE4D_JSM_ROOT="$RESELF_ROOT/data/EE4D-JSM"
export SMPL_ROOT="$RESELF_ROOT/assets"
```

## Training

### Stage 1 · Fine-tune scene geometry

Stage 1 automatically downloads and caches the pretrained Pi3X checkpoint from Hugging Face on the first run. To use a checkpoint downloaded via the official [Pi3 repository](https://github.com/yyfz/Pi3), append `model.ckpt=/path/to/model.safetensors` to the command.

```bash
cd "$RESELF_ROOT/reself/training"
CUDA_VISIBLE_DEVICES=0 python train_geometry.py --config-name stage1 \
  train.gradient_accumulation_steps=4 \
  work_dir="$RESELF_ROOT"
cd "$RESELF_ROOT"
```

### Stage 2 · Train motion reconstruction

Prepare Stage 2 inputs after Stage 1 training. The script uses GPU 0 by default. For multi-GPU sharded export, add `--gpus 0,1` to the same command.

```bash
cd "$RESELF_ROOT/reself/motion"
python prepare_stage2.py --data-root "$EE4D_JSM_ROOT"
cd "$RESELF_ROOT"
```

After preparation, the seven files required for Stage 2 training and testing are organized as follows. `ee_train.pt` and `ee_val.pt` originate from EE4D-Motion and are filtered to retained segments during EE4D-JSM construction. The preparation script generates the other five files.

```text
data/EE4D-JSM/
├── train/
├── val/
└── ee4d_motion_uniegomotion/
    ├── ee_train.pt
    ├── ee_val.pt
    ├── reself_gt_raw_cam_traj_train.pt
    ├── reself_raw_cam_traj_val.pt
    ├── reself_regtokens_train.pt
    ├── reself_regtokens_val.pt
    └── reself_motion_stats_80window.pt
```

```bash
cd "$RESELF_ROOT/reself/training"
CUDA_VISIBLE_DEVICES=0 python train_motion.py \
  CONFIG "$RESELF_ROOT/reself/motion/config.yaml" \
  TRAIN.EXP_PATH "$RESELF_ROOT/outputs/stage2" TRAIN.NUM_GPUS 1
cd "$RESELF_ROOT"
```

### Stage 3 · Train kinematic feedback

Use `outputs/stage1/stage1_scene.bin` and `outputs/stage2/stage2_motion.bin`.

```bash
cd "$RESELF_ROOT/reself/training"
CUDA_VISIBLE_DEVICES=0 python train_geometry.py --config-name stage3 \
  work_dir="$RESELF_ROOT" model.uem_exp_path="$RESELF_ROOT/outputs/stage2"
cd "$RESELF_ROOT"
```

## Testing

The paper reports geometry results from Stage 3 and motion results from Stage 2.

### Geometry testing

The [evaluation frame list](assets/evaluation/frames80.txt) was exported with `pose/select_frames.py` using its default settings of 80 frames, maximum step 10, and seed 2024. Prepare the camera-pose ground truth once.

```bash
cd "$RESELF_ROOT/reself/evaluation/pose"
python prepare_gt.py \
  --root "$EE4D_JSM_ROOT/val" \
  --output-root "$RESELF_ROOT/outputs/protocol/pose_gt_val"
cd "$RESELF_ROOT"
```

```bash
cd "$RESELF_ROOT/reself/evaluation/pose"
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  evaluation=relpose-distance work_dir="$RESELF_ROOT" \
  model.pretrained_model_name_or_path=/path/to/model.bin \
  frame_selection_file="$RESELF_ROOT/assets/evaluation/frames80.txt" \
  output_dir=/path/to/pose_output

cd "$RESELF_ROOT/reself/evaluation/depth"
CUDA_VISIBLE_DEVICES=0 python infer.py \
  evaluation=videodepth work_dir="$RESELF_ROOT" \
  model.pretrained_model_name_or_path=/path/to/model.bin \
  frame_selection_file="$RESELF_ROOT/assets/evaluation/frames80.txt" \
  output_dir=/path/to/depth_output

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  evaluation=videodepth work_dir="$RESELF_ROOT" \
  frame_selection_file="$RESELF_ROOT/assets/evaluation/frames80.txt" \
  align=metric \
  output_dir=/path/to/depth_output
cd "$RESELF_ROOT"
```

### Motion testing

Prepare the motion ground truth using the provided evaluation frame list and the Stage 2 validation camera trajectories.

```bash
cd "$RESELF_ROOT/reself/evaluation/motion"
python prepare_gt.py \
  --frame-selection-file "$RESELF_ROOT/assets/evaluation/frames80.txt" \
  --data-dir "$EE4D_JSM_ROOT"
cd "$RESELF_ROOT"
```

This command predicts camera trajectories and scene features from RGB, then uses them to predict motion. It loads the Stage 1 scene checkpoint and the Stage 2 motion checkpoint.

```bash
cd "$RESELF_ROOT/reself/evaluation/motion"
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --model_load_mode separate \
  --scene_checkpoint "$RESELF_ROOT/outputs/stage1/stage1_scene.bin" \
  --motion_exp_dir "$RESELF_ROOT/outputs/stage2" \
  --data_dir "$EE4D_JSM_ROOT" --bodyscene_dir "$EE4D_JSM_ROOT" \
  --output_dir "$RESELF_ROOT/outputs/evaluation/stage2/online"
cd "$RESELF_ROOT"
```

To test motion using the camera trajectories and scene features saved during [Stage 2 data preparation](#stage-2--train-motion-reconstruction), run the following command. We recommend it for quickly checking Stage 2 training results because it reuses the exported inputs.

```bash
cd "$RESELF_ROOT/reself/evaluation/motion"
python prepare_offline_gt.py CONFIG "$RESELF_ROOT/reself/motion/config.yaml"

mkdir -p "$RESELF_ROOT/outputs/evaluation/stage2/offline"
CUDA_VISIBLE_DEVICES=0 python offline.py \
  CONFIG "$RESELF_ROOT/reself/motion/config.yaml" \
  TRAIN.EXP_PATH "$RESELF_ROOT/outputs/evaluation/stage2/offline" \
  MODEL.CKPT_PATH "$RESELF_ROOT/outputs/stage2/stage2_motion.bin"
cd "$RESELF_ROOT"
```

## 📧 Contact

If you have any questions, feel free to contact: kai11.guan@connect.polyu.hk

## 🤝 Acknowledgments

This project is built upon [Pi3](https://github.com/yyfz/Pi3) and [UniEgoMotion](https://chaitanya100100.github.io/UniEgoMotion/).

See [source attribution and licenses](THIRD_PARTY_NOTICES.md) for upstream code. Model weights, datasets, and SMPL-X assets are distributed separately under their respective terms.

## 📝 Citation

```bibtex
@misc{guan2026reself,
      title={Seeing the World and the Self from Egocentric Video}, 
      author={Kai Guan and Minchao Jiang and Ruichen WangLi and Wentao Zhu and Lei Zhang},
      journal={arXiv preprint arXiv:2609.01276},
      year={2026},
}
```
