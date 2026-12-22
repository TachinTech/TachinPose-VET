#!/usr/bin/env bash
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
    echo "Usage: bash start.sh INPUT_ROOT OUTPUT_ROOT [PORT]"
    echo "       bash start.sh --demo [sandwich|packing|all] [PORT]"
}
demo=
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --demo)
        (( $# <= 3 )) || { usage >&2; exit 2; }
        demo=${2:-sandwich}
        case "$demo" in sandwich|packing|all) ;; *) usage >&2; exit 2 ;; esac
        : "${TACHIN_LOCAL_CONTAINER:=tachinpose_vet_demo}"
        : "${TACHIN_LOCAL_WORK:=$HOME/.local/state/tachinpose-vet-demo}"
        set -- "$here/examples/data" "$here/outputs/demo" "${3:-8820}"
        ;;
    *) (( $# == 2 || $# == 3 )) || { usage >&2; exit 2; } ;;
esac
image=${TACHIN_LOCAL_IMAGE:-ghcr.io/tachintech/tachinpose-vet:1.5.1}
name=${TACHIN_LOCAL_CONTAINER:-tachinpose_vet_local}
port=${3:-8820}
gpu=${TACHIN_LOCAL_GPU:-0}
workers=${TACHIN_LOCAL_WORKERS:-1}
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || die "Invalid TCP port"
[[ "$gpu" =~ ^[0-9]+$ ]] || die "Choose one NVIDIA GPU index"
command -v docker >/dev/null && docker info >/dev/null || die "Docker Engine is required"
command -v nvidia-smi >/dev/null || die "Install the NVIDIA driver and Container Toolkit first"
memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.total --format=csv,noheader,nounits)
[[ "$memory" =~ ^[0-9]+$ ]] || die "Cannot determine GPU memory"
limit=1
if (( memory >= 44000 )); then limit=4
elif (( memory >= 22000 )); then limit=2
fi
[[ "$workers" =~ ^[1-4]$ ]] && (( workers <= limit )) || die "Workers must be 1..$limit for GPU $gpu"
input=$(realpath -m -- "$1")
output=$(realpath -m -- "$2")
work=$(realpath -m -- "${TACHIN_LOCAL_WORK:-$HOME/.local/state/tachinpose-vet}")
cache=$(realpath -m -- "${TACHIN_LOCAL_CACHE:-$HOME/.cache/tachinpose-vet}")
paths=("$input" "$output" "$work" "$cache")
for i in "${!paths[@]}"; do
    a=${paths[i]}
    [[ "$a" != / && "$a" != *,* ]] || die "Use non-root paths without commas"
    for b in "${paths[@]:i+1}"; do
        if [[ "$a/" == "$b/"* || "$b/" == "$a/"* ]]; then
            die "Input, output, queue and cache must use separate directory trees"
        fi
    done
done
if docker container inspect "$name" >/dev/null 2>&1; then
    die "Container $name already exists. Use docker start $name or choose another TACHIN_LOCAL_CONTAINER."
fi
if [[ -n "$demo" ]]; then
    helper_hash=1a1a4cdac66921266272a4d2455ddf6b8cce1b1de3576bc41ead77e61c6365fd
    # A standalone release launcher can fetch its pinned helper on first use.
    helper="$here/examples/download_examples.sh"
    if [[ ! -f "$helper" && -f "$here/download_examples.sh" ]]; then
        helper="$here/download_examples.sh"
    fi
    # A previous standalone launcher may have cached the earlier helper.
    if [[ -f "$helper" && $(sha256sum < "$helper") == "881b8b471c8570ede4b49ddefc0c4cd171ec373e6bc1560f5229e989076b36c5  -" ]]; then
        helper="$here/examples/download_examples-$helper_hash.sh"
    fi
    if [[ ! -f "$helper" ]]; then
        mkdir -p -- "$here/examples"
        temp=$(mktemp -- "$here/examples/.helper.XXXXXXXX")
        trap 'rm -f -- "$temp"' EXIT
        curl -fsSL --retry 3 --connect-timeout 20 --proto '=https' --proto-redir '=https' \
          https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/download_examples.sh -o "$temp"
        (cd "$here/examples" && echo "$helper_hash  ${temp##*/}" | sha256sum --check --status -) ||
          die "Example downloader checksum failed."
        mv -nT -- "$temp" "$helper"
    fi
    [[ $(sha256sum < "$helper") == "$helper_hash  -" ]] ||
      die "Example downloader checksum failed. Use the helper from the same release."
    bash "$helper" "$demo" "$input"
fi
[[ -d "$input" ]] || die "Expected a directory of recordings"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    if ! docker pull "$image"; then
        [[ -z "${TACHIN_LOCAL_IMAGE:-}" && -f "$here/docker/Dockerfile" ]] || die "Cannot pull $image"
        echo "Registry unavailable. Building the workstation from this checkout." >&2
        docker build --build-arg HTTPS_PROXY --build-arg HTTP_PROXY --build-arg NO_PROXY -t "$image" -f "$here/docker/Dockerfile" "$here"
    fi
fi
[[ $(docker image inspect --format '{{index .Config.Labels "com.tachintech.tachinpose.mode"}}' "$image") == local ]] || die "Expected a TachinPose-VET Local image"
mkdir -p -- "$output" "$work" "$cache"
common=(--user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges)
# Only the downloader sees a writable model cache. It never sees recordings.
docker run --rm "${common[@]}" -e HTTPS_PROXY -e HTTP_PROXY -e NO_PROXY --mount "type=bind,src=$cache,dst=/cache" "$image" prepare
docker run -d "${common[@]}" --name "$name" --restart unless-stopped --shm-size 2g \
    --gpus "device=$gpu" --publish "127.0.0.1:$port:5000" \
    -e "LOCAL_MAX_WORKERS=$limit" -e "LOCAL_DEFAULT_WORKERS=$workers" \
    -e "LOCAL_INPUT_DISPLAY=$input" -e "LOCAL_OUTPUT_DISPLAY=$output" \
    -e "EXPORT_MESH=${EXPORT_MESH:-0}" \
    --mount "type=bind,src=$input,dst=/inputs,readonly" \
    --mount "type=bind,src=$output,dst=/output" \
    --mount "type=bind,src=$work,dst=/jobs" \
    --mount "type=bind,src=$cache,dst=/cache,readonly" "$image"
for ((i=0; i<120; i++)); do
    if docker exec "$name" curl -fs http://127.0.0.1:5000/health >/dev/null 2>&1; then
        echo "TachinPose-VET Local is ready at http://127.0.0.1:$port"
        exit 0
    fi
    [[ $(docker inspect -f '{{.State.Status}}' "$name") == running ]] || break
    sleep 1
done
docker logs --tail 25 "$name" >&2
die "Workstation did not become ready. Check docker logs $name"
