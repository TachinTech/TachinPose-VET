#!/usr/bin/env bash
# Download verified recordings without starting Docker or Python.
set -euo pipefail
usage() { echo "Usage: bash download_examples.sh [sandwich|packing|all] [DIRECTORY]"; }
die() { echo "$*" >&2; exit 1; }
(( $# <= 2 )) || { usage >&2; exit 2; }
case "${1:-sandwich}" in
  sandwich) selected=(sandwich) ;;
  packing) selected=(packing) ;;
  all) selected=(sandwich packing) ;;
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
    sandwich) install_example sandwich \
      14a966dcb120b5dda40e940ec43407cf4fb033aa6d97fdb61c3ca1e873bca19a \
      c92e7339f88926b979a4d173b2f426e5a18365acada992c39663ea140b0ea33c ;;
    packing) install_example packing \
      5ccde75e9d5ab4fad2c7451f1f9b93cd3f64829f9f6e956135b34e56203200e2 \
      6b786e20dce397aa454f509942676c37330e627a13dc7301c751e490da395c8f ;;
  esac
done
