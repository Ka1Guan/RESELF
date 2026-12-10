#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

PYTHON_BIN=${PYTHON_BIN:-python}
DATA_DIR=${DATA_DIR:-${EE4D_JSM_ROOT:-${PROJECT_ROOT}/data/EE4D-JSM}}
BODYSCENE_DIR=${BODYSCENE_DIR:-${EE4D_JSM_ROOT:-${PROJECT_ROOT}/data/EE4D-JSM}}
MOTION_DATA_DIR="${DATA_DIR}/ee4d_motion_uniegomotion"
if [[ ! -d "${MOTION_DATA_DIR}" && -d "${DATA_DIR}/uniegomotion" ]]; then
  MOTION_DATA_DIR="${DATA_DIR}/uniegomotion"
fi
SCENE_EXP_DIR=${SCENE_EXP_DIR:-${PROJECT_ROOT}/outputs/stage1}
SCENE_CHECKPOINT=${SCENE_CHECKPOINT:-}
SCENE_CONFIG=${SCENE_CONFIG:-}
TRAIN_GPU_IDS_STR=${TRAIN_GPU_IDS:-0 1 2 3 4 5}
VAL_GPU_IDS_STR=${VAL_GPU_IDS:-6 7}
IMAGE_SIZE=${IMAGE_SIZE:-448}
CHUNK_SIZE=${CHUNK_SIZE:-32}
OVERWRITE=${OVERWRITE:-0}
LOG_DIR=${LOG_DIR:-${PROJECT_ROOT}/outputs/feature_export_logs}

if [[ -z "${SCENE_EXP_DIR}" ]]; then
  echo "SCENE_EXP_DIR must identify the Stage 1 output that generated these tokens" >&2
  exit 2
fi
if [[ -n "${SCENE_CHECKPOINT}" && ! -f "${SCENE_CHECKPOINT}" ]]; then
  echo "Scene checkpoint not found: ${SCENE_CHECKPOINT}" >&2
  exit 1
fi
if [[ -n "${SCENE_CONFIG}" && ! -f "${SCENE_CONFIG}" ]]; then
  echo "Scene configuration not found: ${SCENE_CONFIG}" >&2
  exit 1
fi

read -r -a TRAIN_GPU_IDS <<< "${TRAIN_GPU_IDS_STR}"
read -r -a VAL_GPU_IDS <<< "${VAL_GPU_IDS_STR}"
if [[ ${#TRAIN_GPU_IDS[@]} -lt 1 || ${#VAL_GPU_IDS[@]} -lt 1 ]]; then
  echo "TRAIN_GPU_IDS and VAL_GPU_IDS must each contain at least one GPU id" >&2
  exit 1
fi
mkdir -p "${LOG_DIR}"

common_args=(
  --data_dir "${DATA_DIR}"
  --bodyscene_dir "${BODYSCENE_DIR}"
  --scene_exp_dir "${SCENE_EXP_DIR}"
  --image_size "${IMAGE_SIZE}"
  --chunk_size "${CHUNK_SIZE}"
  --img_name pi3_regtokens
  --img_token_strategy register_tokens
  --img_out_dim -1
  --img_save_dtype float16
)
if [[ -n "${SCENE_CHECKPOINT}" ]]; then
  common_args+=(--scene_checkpoint "${SCENE_CHECKPOINT}")
fi
if [[ -n "${SCENE_CONFIG}" ]]; then
  common_args+=(--scene_config "${SCENE_CONFIG}")
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  common_args+=(--overwrite)
fi

run_train=1
run_val=1
train_target="${MOTION_DATA_DIR}/reself_regtokens_train.pt"
val_target="${MOTION_DATA_DIR}/reself_regtokens_val.pt"
if [[ "${OVERWRITE}" != "1" && ! -e "${train_target}" && -e "${MOTION_DATA_DIR}/egoview_pi3_regtokens_train.pt" ]]; then
  train_target="${MOTION_DATA_DIR}/egoview_pi3_regtokens_train.pt"
fi
if [[ "${OVERWRITE}" != "1" && ! -e "${val_target}" && -e "${MOTION_DATA_DIR}/egoview_pi3_regtokens_val.pt" ]]; then
  val_target="${MOTION_DATA_DIR}/egoview_pi3_regtokens_val.pt"
fi
if [[ "${OVERWRITE}" != "1" && -e "${train_target}" ]]; then
  echo "[keep] ${train_target} already exists"
  run_train=0
fi
if [[ "${OVERWRITE}" != "1" && -e "${val_target}" ]]; then
  echo "[keep] ${val_target} already exists"
  run_val=0
fi

pids=()
labels=()
launch_job() {
  local split=$1
  local num_shards=$2
  local shard_id=$3
  local gpu_id=$4
  local log_path=$5
  echo "[launch] split=${split} shard=${shard_id}/${num_shards} gpu=${gpu_id} log=${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" -m reself.motion.export_features \
    --split "${split}" --num_shards "${num_shards}" --shard_id "${shard_id}" \
    "${common_args[@]}" >"${log_path}" 2>&1 &
  pids+=("$!")
  labels+=("${split}:shard${shard_id}@gpu${gpu_id}")
}

wait_for_jobs() {
  local index failed=0
  for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
      echo "[done] ${labels[$index]}"
    else
      echo "[fail] ${labels[$index]}" >&2
      failed=1
    fi
  done
  pids=()
  labels=()
  return "${failed}"
}

if [[ "${run_train}" == "1" ]]; then
  for index in "${!TRAIN_GPU_IDS[@]}"; do
    launch_job train "${#TRAIN_GPU_IDS[@]}" "${index}" "${TRAIN_GPU_IDS[$index]}" \
      "${LOG_DIR}/train_shard$(printf '%02d' "${index}").log"
  done
fi
if [[ "${run_val}" == "1" ]]; then
  for gpu_id in "${TRAIN_GPU_IDS[@]}"; do
    if [[ " ${VAL_GPU_IDS[*]} " == *" ${gpu_id} "* ]]; then
      wait_for_jobs
      break
    fi
  done
  for index in "${!VAL_GPU_IDS[@]}"; do
    launch_job val "${#VAL_GPU_IDS[@]}" "${index}" "${VAL_GPU_IDS[$index]}" \
      "${LOG_DIR}/val_shard$(printf '%02d' "${index}").log"
  done
fi

wait_for_jobs

if [[ "${run_train}" == "1" && "${#TRAIN_GPU_IDS[@]}" -gt 1 ]]; then
  "${PYTHON_BIN}" -m reself.motion.export_features --split train \
    --num_shards "${#TRAIN_GPU_IDS[@]}" --shard_id 0 --merge_shards "${common_args[@]}"
fi
if [[ "${run_val}" == "1" && "${#VAL_GPU_IDS[@]}" -gt 1 ]]; then
  "${PYTHON_BIN}" -m reself.motion.export_features --split val \
    --num_shards "${#VAL_GPU_IDS[@]}" --shard_id 0 --merge_shards "${common_args[@]}"
fi
echo "[done] Register token extraction and merge finished"
