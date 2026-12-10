#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
OUTPUTS="${ROOT}/outputs"
PYTHON_BIN="${PYTHON_BIN:-python}"
BODYSCENE_DIR="${BODYSCENE_DIR:-${EE4D_JSM_ROOT:-${ROOT}/data/EE4D-JSM}}"
DATA_DIR="${DATA_DIR:-${EE4D_JSM_ROOT:-${ROOT}/data/EE4D-JSM}}"
MOTION_DATA_DIR="${DATA_DIR}/ee4d_motion_uniegomotion"
if [[ ! -d "${MOTION_DATA_DIR}" && -d "${DATA_DIR}/uniegomotion" ]]; then
  MOTION_DATA_DIR="${DATA_DIR}/uniegomotion"
fi
SMPL_ROOT="${SMPL_ROOT:-${ROOT}/assets}"
STAGE1_NAME="${STAGE1_NAME:-stage1}"
STAGE2_NAME="${STAGE2_NAME:-stage2}"
STAGE3_NAME="${STAGE3_NAME:-stage3}"
STAGE1_DIR="${OUTPUTS}/${STAGE1_NAME}"
STAGE2_DIR="${OUTPUTS}/${STAGE2_NAME}"
STAGE3_DIR="${OUTPUTS}/${STAGE3_NAME}"
STAGE1_CKPT="${STAGE1_CKPT:-${STAGE1_DIR}/stage1_scene.bin}"
if [[ ! -f "${STAGE1_CKPT}" && -f "${STAGE1_DIR}/ckpts/best_model/pytorch_model.bin" ]]; then
  STAGE1_CKPT="${STAGE1_DIR}/ckpts/best_model/pytorch_model.bin"
fi
STAGE1_MODEL_CONFIG="${STAGE1_MODEL_CONFIG:-${STAGE1_DIR}/.hydra/config.yaml}"
if [[ ! -f "${STAGE1_MODEL_CONFIG}" && "${STAGE1_MODEL_CONFIG}" == "${STAGE1_DIR}/.hydra/config.yaml" ]]; then
  STAGE1_MODEL_CONFIG="${ROOT}/reself/training/configs/model/scene.yaml"
fi
STAGE2_CKPT="${STAGE2_CKPT:-${STAGE2_DIR}/stage2_motion.bin}"
if [[ ! -f "${STAGE2_CKPT}" && -f "${STAGE2_DIR}/last.ckpt" ]]; then
  STAGE2_CKPT="${STAGE2_DIR}/last.ckpt"
fi
STAGE3_CKPT="${STAGE3_CKPT:-${STAGE3_DIR}/stage3_joint.bin}"
if [[ ! -f "${STAGE3_CKPT}" && -f "${STAGE3_DIR}/ckpts/best_model/pytorch_model.bin" ]]; then
  STAGE3_CKPT="${STAGE3_DIR}/ckpts/best_model/pytorch_model.bin"
fi
SCENE_INIT_CKPT="${SCENE_INIT_CKPT:-hf://yyfz233/Pi3X/model.safetensors}"
MOTION_CONFIG="${MOTION_CONFIG:-${ROOT}/reself/motion/config.yaml}"
MOTION_STATS="${MOTION_STATS:-${MOTION_DATA_DIR}/reself_motion_stats_80window.pt}"
if [[ ! -f "${MOTION_STATS}" && -f "${MOTION_DATA_DIR}/pi3_localroot_beta_ee_train_stats_80window.pt" ]]; then
  MOTION_STATS="${MOTION_DATA_DIR}/pi3_localroot_beta_ee_train_stats_80window.pt"
fi
GT_FILENAME="${GT_FILENAME:-ee4d_bodyscene_val_gt_for_evaluation_pi3_localroot_frames80_stepmax10.pkl}"
FRAME_SELECTION_FILE="${FRAME_SELECTION_FILE:-${ROOT}/assets/evaluation/frames80.txt}"
RELPOSE_GT_DIR="${RELPOSE_GT_DIR:-${OUTPUTS}/protocol/pose_gt_val}"
STAGE1_GPUS="${STAGE1_GPUS:-0,1,2,3}"
STAGE2_GPUS="${STAGE2_GPUS:-0,1}"
STAGE3_GPUS="${STAGE3_GPUS:-0,1}"
EVAL_GPU="${EVAL_GPU:-0}"
DEPTH_GPUS="${DEPTH_GPUS:-0,1}"
export BODYSCENE_DIR DATA_DIR SMPL_ROOT MOTION_STATS GT_FILENAME

usage() {
  cat <<'EOF'
Usage: bash scripts/pipeline.sh COMMAND

  check             Check Stage 2 direct train/test files
  prepare-geometry  Build EE4D validation pose GT and the shared 80-frame list
  stage1-train      Fine-tune the scene model on EE4D
  stage1-relpose    Evaluate Stage 1 relative pose
  stage1-depth      Infer and evaluate Stage 1 video depth
  stage2-tokens     Export Stage 1 register tokens
  stage2-traj       Export Stage 1 validation camera trajectory (skips existing output)
  stage2-offline-gt Export contiguous-window evaluation GT for Stage 2
  prepare-motion-gt Export frame-selected GT for online Stage 2 and Stage 3
  stage2-train      Train the motion model on existing processed motion files
  stage2-resume     Resume from the Stage 2 checkpoint
  stage2-validate   Validate the motion model
  stage2-test       Evaluate motion with offline conditions
  stage2-online-test  Evaluate motion from RGB with Stage 1 and Stage 2
  stage3-train      Refine the camera head using motion feedback
  stage3-relpose    Evaluate Stage 3 relative pose
  stage3-depth      Infer and evaluate Stage 3 video depth
  stage3-motion     Evaluate Stage 3 online joint motion

Environment: PYTHON_BIN, BODYSCENE_DIR, DATA_DIR, SMPL_ROOT,
STAGE1_GPUS, STAGE2_GPUS, STAGE3_GPUS, EVAL_GPU, DEPTH_GPUS.
Set DRY_RUN=1 to print commands without running them. Stage 2 feature
files are preserved unless OVERWRITE=1 is set explicitly. Training will
refuse to reuse an output containing a checkpoint unless
ALLOW_EXISTING_OUTPUT=1 is set explicitly.
EOF
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_dir() {
  if [[ ! -d "$1" ]]; then
    echo "Missing required directory: $1" >&2
    exit 1
  fi
}

guard_train_output() {
  local checkpoint="$1"
  if [[ -f "${checkpoint}" && "${ALLOW_EXISTING_OUTPUT:-0}" != 1 && "${DRY_RUN:-0}" != 1 ]]; then
    echo "Checkpoint already exists: ${checkpoint}" >&2
    echo "Choose a new STAGE*_NAME or set ALLOW_EXISTING_OUTPUT=1 intentionally." >&2
    exit 1
  fi
}

run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

gpu_count() {
  local -a ids
  IFS=',' read -r -a ids <<< "$1"
  echo "${#ids[@]}"
}

train_geometry() {
  local gpus="$1"
  shift
  if [[ "$(gpu_count "${gpus}")" == 1 ]]; then
    run env CUDA_VISIBLE_DEVICES="${gpus}" "${PYTHON_BIN}" -m reself.training.train_geometry "$@"
    return
  fi
  run env CUDA_VISIBLE_DEVICES="${gpus}" "${PYTHON_BIN}" -m accelerate.commands.launch \
    --config_file reself/training/configs/accelerate/ddp.yaml \
    --gpu_ids "${gpus}" --num_processes "$(gpu_count "${gpus}")" \
    --num_machines 1 --main_process_port 0 --module reself.training.train_geometry "$@"
}

eval_geometry() {
  local stage="$1" metric="$2" name ckpt model output
  if [[ "${stage}" == stage1 ]]; then
    name="${STAGE1_NAME}" ckpt="${STAGE1_CKPT}" model=scene
  else
    name="${STAGE3_NAME}" ckpt="${STAGE3_CKPT}" model=joint
  fi
  require_file "${ckpt}"
  require_file "${FRAME_SELECTION_FILE}"
  require_dir "${BODYSCENE_DIR}/val"
  if [[ "${metric}" == relpose ]]; then
    require_dir "${RELPOSE_GT_DIR}"
    output="${OUTPUTS}/evaluation/${name}/pose"
    run env CUDA_VISIBLE_DEVICES="${EVAL_GPU}" MOTION_EXP_DIR="${STAGE2_DIR}" \
      "${PYTHON_BIN}" -m reself.evaluation.pose.evaluate \
      evaluation=relpose-distance "name=${name}_relpose_frames80_best" \
      'eval_datasets=[ee4d]' "model.model_name=${model}" \
      "model.pretrained_model_name_or_path=${ckpt}" \
      "data.ee4d.root_path=${BODYSCENE_DIR}/val" \
      "data.ee4d.anno_root=${RELPOSE_GT_DIR}" load_img_size=448 \
      "output_dir=${output}" sequence_selection_file=null \
      "frame_selection_file=${FRAME_SELECTION_FILE}" save_suffix=frames80_best
  else
    output="${OUTPUTS}/evaluation/${name}/depth"
    run env CUDA_VISIBLE_DEVICES="${DEPTH_GPUS}" MOTION_EXP_DIR="${STAGE2_DIR}" \
      "${PYTHON_BIN}" -m reself.evaluation.depth.infer \
      evaluation=videodepth "name=${name}_depth_frames80_best" \
      'eval_datasets=[ee4d]' "model.model_name=${model}" \
      "model.pretrained_model_name_or_path=${ckpt}" \
      "data.ee4d.root_path=${BODYSCENE_DIR}/val" "output_dir=${output}" \
      sequence_selection_file=null "frame_selection_file=${FRAME_SELECTION_FILE}" \
      load_img_size=448 "gpu_ids=[$(seq -s, 0 $(( $(gpu_count "${DEPTH_GPUS}") - 1 )))]"
    run env CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" -m reself.evaluation.depth.evaluate \
      evaluation=videodepth 'eval_datasets=[ee4d]' \
      "data.ee4d.root_path=${BODYSCENE_DIR}/val" "output_dir=${output}" \
      sequence_selection_file=null "frame_selection_file=${FRAME_SELECTION_FILE}" \
      align=metric save_suffix=frames80_best
    run env CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" -m reself.evaluation.depth.evaluate \
      evaluation=videodepth 'eval_datasets=[ee4d]' \
      "data.ee4d.root_path=${BODYSCENE_DIR}/val" "output_dir=${output}" \
      sequence_selection_file=null "frame_selection_file=${FRAME_SELECTION_FILE}" \
      'align="scale&shift"' save_suffix=frames80_best
  fi
}

uem_args=(CONFIG "${MOTION_CONFIG}" DATA.DATA_DIR "${DATA_DIR}" DATA.BODYSCENE_DIR "${BODYSCENE_DIR}")
mode="${1:-help}"
case "${mode}" in
  help|-h|--help) usage ;;
  prepare-geometry)
    require_dir "${BODYSCENE_DIR}/val"
    run "${PYTHON_BIN}" -m reself.evaluation.pose.prepare_gt \
      --root "${BODYSCENE_DIR}/val" --output-root "${RELPOSE_GT_DIR}"
    if [[ ! -f "${FRAME_SELECTION_FILE}" ]]; then
      run "${PYTHON_BIN}" -m reself.evaluation.pose.select_frames \
        --root "${BODYSCENE_DIR}/val" --output "${FRAME_SELECTION_FILE}"
    fi
    ;;
  check)
    run "${PYTHON_BIN}" -m reself.motion.check_inputs \
      --mode all --data_dir "${DATA_DIR}" --bodyscene_dir "${BODYSCENE_DIR}" \
      --scene_exp_dir "${STAGE1_DIR}" --motion_checkpoint "${STAGE2_CKPT}" \
      --scene_config "${STAGE1_MODEL_CONFIG}" --scene_checkpoint "${STAGE1_CKPT}" \
      --smpl_root "${SMPL_ROOT}"
    ;;
  stage1-train)
    if [[ "${SCENE_INIT_CKPT}" != hf://* ]]; then
      require_file "${SCENE_INIT_CKPT}"
    fi
    require_dir "${BODYSCENE_DIR}/train"
    guard_train_output "${STAGE1_CKPT}"
    train_geometry "${STAGE1_GPUS}" --config-name stage1 \
      "name=${STAGE1_NAME}" "model.ckpt=${SCENE_INIT_CKPT}" \
      train.gradient_accumulation_steps=2 train.find_unused_parameters=true \
      "train_dataset.EE4D.data_root=${BODYSCENE_DIR}" \
      "test_dataset.EE4D.data_root=${BODYSCENE_DIR}"
    ;;
  stage1-relpose|stage3-relpose) eval_geometry "${mode%%-*}" relpose ;;
  stage1-depth|stage3-depth) eval_geometry "${mode%%-*}" depth ;;
  stage2-tokens)
    require_file "${STAGE1_CKPT}"
    require_file "${STAGE1_MODEL_CONFIG}"
    run env PYTHON_BIN="${PYTHON_BIN}" DATA_DIR="${DATA_DIR}" \
      BODYSCENE_DIR="${BODYSCENE_DIR}" SCENE_EXP_DIR="${STAGE1_DIR}" \
      MODEL_LOAD_MODE=separate SCENE_CHECKPOINT="${STAGE1_CKPT}" SCENE_CONFIG="${STAGE1_MODEL_CONFIG}" \
      TRAIN_GPU_IDS="${TOKEN_TRAIN_GPUS:-0 1 2 3 4 5}" \
      VAL_GPU_IDS="${TOKEN_VAL_GPUS:-6 7}" OVERWRITE="${OVERWRITE:-0}" \
      bash "${ROOT}/scripts/export_features.sh"
    ;;
  stage2-traj)
    require_file "${STAGE1_CKPT}"
    target="${MOTION_DATA_DIR}/reself_raw_cam_traj_val.pt"
    if [[ "${OVERWRITE:-0}" != 1 && ( -e "${target}" || -e "${MOTION_DATA_DIR}/egoview_pi3_raw_cam_traj_val.pt" ) ]]; then
      echo "[keep] ${target}; set OVERWRITE=1 to regenerate"; exit 0
    fi
    require_dir "${BODYSCENE_DIR}/val"
    output="${OUTPUTS}/evaluation/export_camframe_rootpose_${STAGE1_NAME}"
    run env CUDA_VISIBLE_DEVICES="${DEPTH_GPUS}" "${PYTHON_BIN}" -m reself.evaluation.pose.export \
      evaluation=export-trajectory export_mode=full_sequence \
      'eval_datasets=[ee4d]' model.model_name=scene \
      "model.pretrained_model_name_or_path=${STAGE1_CKPT}" \
      "data.ee4d.root_path=${BODYSCENE_DIR}/val" \
      "data.ee4d.anno_root=${RELPOSE_GT_DIR}" load_img_size=448 \
      "output_dir=${output}" save_suffix=val_fullseq_max1000_rows \
      max_infer_frames=1000 sequence_selection_file=null frame_selection_file=null \
      overwrite=true \
      "gpu_ids=[$(seq -s, 0 $(( $(gpu_count "${DEPTH_GPUS}") - 1 )))]"
    run mkdir -p "${MOTION_DATA_DIR}"
    run cp "${output}/reself_camframe_rootpose_ee4d-val_fullseq_max1000_rows.pt" "${target}"
    ;;
  stage2-offline-gt)
    run "${PYTHON_BIN}" -m reself.evaluation.motion.prepare_offline_gt "${uem_args[@]}"
    ;;
  prepare-motion-gt)
    require_file "${FRAME_SELECTION_FILE}"
    run "${PYTHON_BIN}" -m reself.evaluation.motion.prepare_gt \
      --frame-selection-file "${FRAME_SELECTION_FILE}" --data-dir "${DATA_DIR}" \
      --out-name "${GT_FILENAME}"
    ;;
  stage2-train|stage2-resume|stage2-validate|stage2-test)
    require_file "${MOTION_CONFIG}"
    require_file "${SMPL_ROOT}/smplx/SMPLX_NEUTRAL.npz"
    cd "${ROOT}"
    if [[ "${mode}" == stage2-train || "${mode}" == stage2-resume ]]; then
      extra=()
      if [[ "${mode}" == stage2-resume ]]; then
        require_file "${STAGE2_CKPT}"
        extra=(MODEL.CKPT_PATH "${STAGE2_CKPT}")
      else
        guard_train_output "${STAGE2_CKPT}"
      fi
      run env CUDA_VISIBLE_DEVICES="${STAGE2_GPUS}" SMPL_ROOT="${SMPL_ROOT}" \
        "${PYTHON_BIN}" -m reself.training.train_motion \
        "${uem_args[@]}" TRAIN.EXP_PATH "${STAGE2_DIR}" \
        TRAIN.NUM_GPUS "$(gpu_count "${STAGE2_GPUS}")" "${extra[@]}"
    elif [[ "${mode}" == stage2-validate ]]; then
      require_file "${STAGE2_CKPT}"
      run env CUDA_VISIBLE_DEVICES="${EVAL_GPU}" SMPL_ROOT="${SMPL_ROOT}" \
        "${PYTHON_BIN}" -m reself.training.train_motion \
        "${uem_args[@]}" TRAIN.EXP_PATH "${STAGE2_DIR}" TRAIN.NUM_GPUS 1 \
        TRAIN.ONLY_VALIDATE True MODEL.CKPT_PATH "${STAGE2_CKPT}"
    else
      require_file "${STAGE2_CKPT}"
      output="${OFFLINE_MOTION_OUTPUT:-${OUTPUTS}/evaluation/${STAGE2_NAME}/offline}"
      run mkdir -p "${output}"
      run env CUDA_VISIBLE_DEVICES="${EVAL_GPU}" SMPL_ROOT="${SMPL_ROOT}" \
        "${PYTHON_BIN}" -m reself.evaluation.motion.offline \
        "${uem_args[@]}" TRAIN.EXP_PATH "${output}" \
        MODEL.CKPT_PATH "${STAGE2_CKPT}"
    fi
    ;;
  stage2-online-test)
    require_file "${STAGE1_CKPT}"
    require_file "${STAGE2_CKPT}"
    require_file "${MOTION_STATS}"
    require_file "${MOTION_DATA_DIR}/ee_val.pt"
    require_file "${MOTION_DATA_DIR}/${GT_FILENAME}"
    output="${STAGE2_ONLINE_EVAL_DIR:-${OUTPUTS}/evaluation/${STAGE2_NAME}/online}"
    run env PYTHON_BIN="${PYTHON_BIN}" GPUS="${ONLINE_EVAL_GPUS:-${EVAL_GPU}}" \
      MODEL_LOAD_MODE=separate SCENE_CHECKPOINT="${STAGE1_CKPT}" MOTION_EXP_DIR="${STAGE2_DIR}" \
      MOTION_CHECKPOINT="${STAGE2_CKPT}" MOTION_STATS="${MOTION_STATS}" \
      DATA_DIR="${DATA_DIR}" BODYSCENE_DIR="${BODYSCENE_DIR}" \
      OUTPUT_DIR="${output}" \
      bash "${ROOT}/scripts/evaluate_motion.sh"
    ;;
  stage3-train)
    require_file "${STAGE1_CKPT}"
    require_file "${STAGE2_CKPT}"
    require_file "${MOTION_STATS}"
    guard_train_output "${STAGE3_CKPT}"
    MOTION_EXP_DIR="${STAGE2_DIR}" train_geometry "${STAGE3_GPUS}" --config-name stage3 \
      "name=${STAGE3_NAME}" "model.ckpt=${STAGE1_CKPT}" \
      "model.uem_exp_path=${STAGE2_DIR}" "model.uem_ckpt_path=${STAGE2_CKPT}" \
      "model.uem_stats_path=${MOTION_STATS}" train.find_unused_parameters=true \
      "train_dataset.EE4D_UEM.data_root=${BODYSCENE_DIR}" \
      "train_dataset.EE4D_UEM.uem_data_dir=${DATA_DIR}" \
      "test_dataset.EE4D_UEM.data_root=${BODYSCENE_DIR}" \
      "test_dataset.EE4D_UEM.uem_data_dir=${DATA_DIR}"
    ;;
  stage3-motion)
    require_file "${STAGE3_CKPT}"
    require_file "${MOTION_STATS}"
    require_file "${MOTION_DATA_DIR}/${GT_FILENAME}"
    run env PYTHON_BIN="${PYTHON_BIN}" GPUS="${ONLINE_EVAL_GPUS:-${EVAL_GPU}}" \
      OUTPUT_DIR="${OUTPUTS}/evaluation/${STAGE3_NAME}/motion" MODEL_PATH="${STAGE3_CKPT}" MOTION_EXP_DIR="${STAGE2_DIR}" \
      DATA_DIR="${DATA_DIR}" BODYSCENE_DIR="${BODYSCENE_DIR}" \
      bash "${ROOT}/scripts/evaluate_motion.sh"
    ;;
  *) echo "Unknown command: ${mode}" >&2; usage >&2; exit 2 ;;
esac
