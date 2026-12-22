#!/usr/bin/env bash
# Download verified recordings without starting Docker or Python.
set -euo pipefail
usage() { echo "Usage: bash download_examples.sh [ball|pen|all] [DIRECTORY]"; }
die() { echo "$*" >&2; exit 1; }
(( $# <= 2 )) || { usage >&2; exit 2; }
case "${1:-ball}" in
  ball) selected=(ball) ;;
  pen) selected=(pen) ;;
  all) selected=(ball pen) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
base=https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dest=${2:-$here/data}
mkdir -p -- "$dest"
dest=$(realpath -e -- "$dest")
command -v sha256sum >/dev/null || die "Install GNU coreutils for sha256sum."
echo "Example recordings are for testing TachinPose-VET only. Terms: $base/DATA_LICENSE.txt"
verify() (
  cd -- "$1" || exit 1
  [[ -f SHA256SUMS && ! -L SHA256SUMS ]] || exit 1
  echo "$2  SHA256SUMS" | sha256sum --check --status - || exit 1
  sha256sum --check --status SHA256SUMS
)
install_example() (
  local name=$1 archive=$2 manifest=$3 path="$dest/$1" tmp
  if [[ -e "$path" || -L "$path" ]]; then
    [[ -d "$path" && ! -L "$path" ]] && verify "$path" "$manifest" ||
      die "Unverified existing directory $path. Move it aside or choose another directory."
    echo "Verified existing $path"
    exit 0
  fi
  for program in curl unzip; do
    command -v "$program" >/dev/null || die "Install $program to download examples."
  done
  tmp=$(mktemp -d -- "$dest/.download.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  curl --fail --location --retry 3 --connect-timeout 20 --proto '=https' --proto-redir '=https' \
    --show-error --silent "$base/demo_$name.zip" --output "$tmp/example.zip"
  (cd "$tmp" && echo "$archive  example.zip" | sha256sum --check --status -) ||
    die "Archive checksum failed for $name."
  unzip -q "$tmp/example.zip" -d "$tmp"
  verify "$tmp/$name" "$manifest" || die "File verification failed for $name."
  mv -nT -- "$tmp/$name" "$path"
  verify "$path" "$manifest" || die "Cannot install $path."
  echo "Verified $path"
)
for item in "${selected[@]}"; do
  case "$item" in
    ball) install_example ball_handling \
      4b15d0ff136deaef4550f0274f465e3b1c63c76b795c769af52e3fd3a258740a \
      e1578575aff58f2363bd6f659bac055b9122a2408259ed031bc05cdeb4bfc8f6 ;;
    pen) install_example pen_handling \
      53bd69e83151f4896fdf0976333d2f17fc0704a605b7e5e257fd4b4270c44be4 \
      a2e13d961a2a268375db2d7ef42967dfe46c3a5e57b6b8a4f4b6a362fb5f8381 ;;
  esac
done
