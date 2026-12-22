#!/usr/bin/env bash
# Offline batch: slam-fisheye session -> EuRoC -> Basalt VIO.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SCENE_NAME="${SCENE_NAME:-scene01}"
SCENE_DIR="${SCENE_DIR:-${ROOT}/data/${SCENE_NAME}}"
EUROC_DIR="${EUROC_DIR:-${SCENE_DIR}/euroc}"
CALIB_JSON="${CALIB_JSON:-${ROOT}/calib/result/calibration.json}"
MAX_FRAMES="${MAX_FRAMES:-0}"
WORKERS="${WORKERS:-0}"
COPY_IMAGES="${COPY_IMAGES:-0}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"

log() { echo "[run_offline_pipeline] $*"; }
die() { echo "[run_offline_pipeline] ERROR: $*" >&2; exit 1; }

[[ -d "${SCENE_DIR}" ]] || die "Missing session dir: ${SCENE_DIR}"
[[ -f "${CALIB_JSON}" ]] || die "Missing calibration: ${CALIB_JSON}"

PREP_ARGS=(
  python "${ROOT}/scripts/prepare_euroc_dataset.py"
  --scene-dir "${SCENE_DIR}"
  --output-dir "${EUROC_DIR}"
  --workers "${WORKERS}"
)
[[ "${COPY_IMAGES}" == "1" ]] && PREP_ARGS+=(--copy)
[[ "${FORCE_PREPARE}" == "1" ]] && PREP_ARGS+=(--force)
[[ "${MAX_FRAMES}" != "0" ]] && PREP_ARGS+=(--max-frames "${MAX_FRAMES}")

log "Step 1/2: export EuRoC (symlink=$([[ ${COPY_IMAGES} == 1 ]] && echo 0 || echo 1))"
"${PREP_ARGS[@]}"

log "Step 2/2: run Basalt VIO"
export SCENE_NAME DATASET_DIR="${EUROC_DIR}" CALIB_JSON MAX_FRAMES
bash "${ROOT}/scripts/basalt/run_basalt_vio.sh"
