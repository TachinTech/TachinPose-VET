#!/usr/bin/env bash
# Source this file to put Basalt binaries and shared libraries on PATH/LD_LIBRARY_PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export TACHIN_SLAM_ROOT="${ROOT}"

# Prefer project-local install, then user install, then system.
if [[ -d "${ROOT}/.local/bin" ]]; then
  export PATH="${ROOT}/.local/bin:${PATH}"
  export LD_LIBRARY_PATH="${ROOT}/.local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ -d "${HOME}/.local/bin" ]]; then
  case ":${PATH}:" in
    *:"${HOME}/.local/bin":*) ;;
    *) export PATH="${HOME}/.local/bin:${PATH}" ;;
  esac
  case ":${LD_LIBRARY_PATH:-}:" in
    *:"${HOME}/.local/lib":*) ;;
    *)
      if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        export LD_LIBRARY_PATH="${HOME}/.local/lib:${LD_LIBRARY_PATH}"
      else
        export LD_LIBRARY_PATH="${HOME}/.local/lib"
      fi
      ;;
  esac
fi

if [[ -d "${ROOT}/.local/etc/basalt" ]]; then
  export BASALT_DATA_DIR="${ROOT}/.local/etc/basalt"
elif [[ -d "${HOME}/.local/etc/basalt" ]]; then
  export BASALT_DATA_DIR="${HOME}/.local/etc/basalt"
else
  export BASALT_DATA_DIR="${ROOT}/configs/basalt"
fi

export BASALT_VIO_CONFIG="${BASALT_VIO_CONFIG:-${BASALT_DATA_DIR}/euroc_config.json}"
