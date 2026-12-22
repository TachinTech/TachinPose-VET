#!/usr/bin/env bash
set -euo pipefail
cd /app
case "${1:-serve}" in
  prepare)
    mkdir -p /cache/{weights,soma}
    cp /app/asset_manifest.json /cache/soma/asset_manifest.json
    exec python download_weights.py
    ;;
  serve)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    if ! python -c "from pathlib import Path; import sys; sys.exit(Path('asset_manifest.json').read_bytes() != Path('/cache/soma/asset_manifest.json').read_bytes())"; then
      echo "Model cache is missing or out of date. Run the prepare command first." >&2
      exit 1
    fi
    python download_weights.py --check
    exec python -m local.server
    ;;
  *) exec "$@" ;;
esac
