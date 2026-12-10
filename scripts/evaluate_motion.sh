#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
GPUS="${GPUS:-${GPU}}"
MODEL_LOAD_MODE="${MODEL_LOAD_MODE:-joint}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/outputs/stage3/stage3_joint.bin}"
SCENE_CHECKPOINT="${SCENE_CHECKPOINT:-${PROJECT_DIR}/outputs/stage1/stage1_scene.bin}"
if [[ ! -f "${MODEL_PATH}" && -f "${PROJECT_DIR}/outputs/stage3/ckpts/best_model/pytorch_model.bin" ]]; then
  MODEL_PATH="${PROJECT_DIR}/outputs/stage3/ckpts/best_model/pytorch_model.bin"
fi
if [[ ! -f "${SCENE_CHECKPOINT}" && -f "${PROJECT_DIR}/outputs/stage1/ckpts/best_model/pytorch_model.bin" ]]; then
  SCENE_CHECKPOINT="${PROJECT_DIR}/outputs/stage1/ckpts/best_model/pytorch_model.bin"
fi
MOTION_EXP_DIR="${MOTION_EXP_DIR:-${PROJECT_DIR}/outputs/stage2}"
MOTION_CHECKPOINT="${MOTION_CHECKPOINT:-}"
UEM_IMG_CONDITION_MODE="${UEM_IMG_CONDITION_MODE:-register_tokens_2048}"
DATA_DIR="${DATA_DIR:-${EE4D_JSM_ROOT:-${PROJECT_DIR}/data/EE4D-JSM}}"
BODYSCENE_DIR="${BODYSCENE_DIR:-${EE4D_JSM_ROOT:-${PROJECT_DIR}/data/EE4D-JSM}}"
MOTION_DATA_DIR="${DATA_DIR}/ee4d_motion_uniegomotion"
if [[ ! -d "${MOTION_DATA_DIR}" && -d "${DATA_DIR}/uniegomotion" ]]; then
  MOTION_DATA_DIR="${DATA_DIR}/uniegomotion"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/evaluation/stage3/motion}"
GT_FILENAME="${GT_FILENAME:-ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_frames80_stepmax10.pkl}"
EVAL_MODE="${EVAL_MODE:-gt_windows}"
WINDOW="${WINDOW:-80}"
STATS_FILENAME="${STATS_FILENAME:-reself_motion_stats_80window.pt}"
LOAD_IMG_SIZE="${LOAD_IMG_SIZE:-448}"
BATCH_SIZE="${BATCH_SIZE:-1}"
METRIC_PROFILE="${METRIC_PROFILE:-legacy}"
DEVICE="${DEVICE:-cuda}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
export MOTION_EXP_DIR="${MOTION_EXP_DIR}"
export DATA_DIR
export MOTION_STATS="${MOTION_STATS:-${MOTION_DATA_DIR}/${STATS_FILENAME}}"
if [[ ! -f "${MOTION_STATS}" && "${STATS_FILENAME}" == reself_motion_stats_80window.pt && -f "${MOTION_DATA_DIR}/pi3_localroot_beta_ee_train_stats_80window.pt" ]]; then
  export MOTION_STATS="${MOTION_DATA_DIR}/pi3_localroot_beta_ee_train_stats_80window.pt"
fi

cd "${PROJECT_DIR}"

COMMON_ARGS=(
  --model_load_mode "${MODEL_LOAD_MODE}" \
  --model_path "${MODEL_PATH}" \
  --scene_checkpoint "${SCENE_CHECKPOINT}" \
  --motion_exp_dir "${MOTION_EXP_DIR}" \
  --uem_img_condition_mode "${UEM_IMG_CONDITION_MODE}" \
  --data_dir "${DATA_DIR}" \
  --bodyscene_dir "${BODYSCENE_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --gt_filename "${GT_FILENAME}" \
  --eval_mode "${EVAL_MODE}" \
  --window "${WINDOW}" \
  --stats_filename "${STATS_FILENAME}" \
  --load_img_size "${LOAD_IMG_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --metric_profile "${METRIC_PROFILE}" \
  --device "${DEVICE}"
)

if [[ -n "${MOTION_CHECKPOINT}" ]]; then
  COMMON_ARGS+=(--motion_checkpoint "${MOTION_CHECKPOINT}")
fi

has_arg() {
  local needle="$1"
  shift
  for arg in "$@"; do
    if [[ "${arg}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
NUM_SHARDS="${#GPU_ARRAY[@]}"

if [[ "${NUM_SHARDS}" -le 1 ]] || has_arg "--summary_only" "$@"; then
  CUDA_VISIBLE_DEVICES="${GPU_ARRAY[0]}" MPLCONFIGDIR="${MPLCONFIGDIR}" "${PYTHON_BIN}" -m reself.evaluation.motion.infer \
    "${COMMON_ARGS[@]}" \
    "$@"
  exit $?
fi

if has_arg "--save_legacy_pkl" "$@"; then
  echo "--save_legacy_pkl is not supported with multi-GPU sharded inference because shards would race on one pkl file." >&2
  exit 2
fi

mkdir -p "${LOG_DIR}"
echo "Launching ${NUM_SHARDS} motion evaluation shards on GPUS=${GPUS}"
echo "Shard logs: ${LOG_DIR}"

pids=()
for shard_id in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[${shard_id}]// /}"
  log_file="${LOG_DIR}/shard_${shard_id}_gpu_${gpu}.log"
  (
    CUDA_VISIBLE_DEVICES="${gpu}" MPLCONFIGDIR="${MPLCONFIGDIR}" "${PYTHON_BIN}" -m reself.evaluation.motion.infer \
      "${COMMON_ARGS[@]}" \
      --num_shards "${NUM_SHARDS}" \
      --shard_id "${shard_id}" \
      --skip_summary \
      "$@"
  ) >"${log_file}" 2>&1 &
  pids+=("$!")
  echo "  shard ${shard_id}/${NUM_SHARDS} -> GPU ${gpu}, log ${log_file}"
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ "${status}" -ne 0 ]]; then
  echo "At least one motion evaluation shard failed. Check logs under ${LOG_DIR}." >&2
  exit "${status}"
fi

if has_arg "--skip_metrics" "$@"; then
  echo "All shards finished. Metrics were skipped, so no summary was written."
  exit 0
fi

CUDA_VISIBLE_DEVICES="${GPU_ARRAY[0]}" MPLCONFIGDIR="${MPLCONFIGDIR}" "${PYTHON_BIN}" -m reself.evaluation.motion.infer \
  "${COMMON_ARGS[@]}" \
  --summary_only \
  "$@"
