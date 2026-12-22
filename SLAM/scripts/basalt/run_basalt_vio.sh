#!/usr/bin/env bash
# End-to-end Basalt VIO runner: EuRoC dataset + calibration -> odometry trajectory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/basalt/env_basalt.sh"

SCENE_NAME="${SCENE_NAME:-scene01}"
DATASET_DIR="${DATASET_DIR:-${ROOT}/data/${SCENE_NAME}/euroc}"
CALIB_JSON="${CALIB_JSON:-${ROOT}/data/${SCENE_NAME}/basalt_calib.json}"
CONFIG_PATH="${CONFIG_PATH:-${BASALT_VIO_CONFIG}}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/basalt_vio/${SCENE_NAME}}"
TRAJ_FMT="${TRAJ_FMT:-tum}"          # tum | euroc | kitti
SHOW_GUI="${SHOW_GUI:-0}"
NUM_THREADS="${NUM_THREADS:-0}"
MAX_FRAMES="${MAX_FRAMES:-0}"
USE_IMU="${USE_IMU:-1}"
USE_DOUBLE="${USE_DOUBLE:-0}"

log() { echo "[run_basalt_vio] $*"; }
die() { echo "[run_basalt_vio] ERROR: $*" >&2; exit 1; }

# Resolve relative paths against repo ROOT *before* cd into OUTPUT_DIR.
abs_path() {
  local p="$1"
  if [[ "${p}" = /* ]]; then
    printf '%s\n' "${p}"
  else
    printf '%s\n' "${ROOT}/${p}"
  fi
}

DATASET_DIR="$(abs_path "${DATASET_DIR}")"
CALIB_JSON="$(abs_path "${CALIB_JSON}")"
CONFIG_PATH="$(abs_path "${CONFIG_PATH}")"
OUTPUT_DIR="$(abs_path "${OUTPUT_DIR}")"

[[ -d "${DATASET_DIR}/mav0" ]] || die "EuRoC dataset not found: ${DATASET_DIR}/mav0 (run prepare_euroc first)"
[[ -f "${CALIB_JSON}" ]] || die "Calibration not found: ${CALIB_JSON}"
[[ -f "${CONFIG_PATH}" ]] || die "VIO config not found: ${CONFIG_PATH}"
command -v basalt_vio >/dev/null 2>&1 || die "basalt_vio not in PATH. See the Basalt installation instructions in README.md"

mkdir -p "${OUTPUT_DIR}"
cd "${OUTPUT_DIR}"

ARGS=(
  basalt_vio
  --dataset-path "${DATASET_DIR}"
  --cam-calib "${CALIB_JSON}"
  --dataset-type euroc
  --config-path "${CONFIG_PATH}"
  --save-trajectory "${TRAJ_FMT}"
  --show-gui "${SHOW_GUI}"
  --use-imu "${USE_IMU}"
  --use-double "${USE_DOUBLE}"
)

if [[ -n "${MARG_DATA:-}" ]]; then
  ARGS+=(--marg-data "${MARG_DATA}")
else
  ARGS+=(--marg-data "${OUTPUT_DIR}/marg_data")
fi

if [[ "${NUM_THREADS}" != "0" ]]; then
  ARGS+=(--num-threads "${NUM_THREADS}")
fi
if [[ "${MAX_FRAMES}" != "0" ]]; then
  ARGS+=(--max-frames "${MAX_FRAMES}")
fi

log "Running Basalt VIO"
log "  dataset: ${DATASET_DIR}"
log "  calib:   ${CALIB_JSON}"
log "  output:  ${OUTPUT_DIR}"
log "  format:  ${TRAJ_FMT}"

"${ARGS[@]}"

case "${TRAJ_FMT}" in
  tum) TRAJ_FILE="trajectory.txt" ;;
  euroc) TRAJ_FILE="trajectory.csv" ;;
  kitti) TRAJ_FILE="trajectory_kitti.txt" ;;
  *) die "Unknown TRAJ_FMT=${TRAJ_FMT}" ;;
esac

if [[ ! -f "${OUTPUT_DIR}/${TRAJ_FILE}" ]]; then
  die "Expected trajectory file missing: ${OUTPUT_DIR}/${TRAJ_FILE}"
fi

python "${ROOT}/scripts/export_basalt_trajectory.py" \
  --input "${OUTPUT_DIR}/${TRAJ_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --format "${TRAJ_FMT}"

log "Done."
log "  raw trajectory: ${OUTPUT_DIR}/${TRAJ_FILE}"
log "  TUM export:     ${OUTPUT_DIR}/trajectory_tum.txt"
log "  NPZ export:     ${OUTPUT_DIR}/trajectory.npz"
