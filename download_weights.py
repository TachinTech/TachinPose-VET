"""Download and verify the TachinPose-VET inference assets."""

import argparse
from pathlib import Path

from tachinpose_v17.assets import ROOT, assets, check_assets
from tachinpose_v17.provenance import file_sha256


def download():
    from huggingface_hub import hf_hub_download

    for bundle, name, path, expected in assets():
        if path.is_file() and file_sha256(path) == expected:
            continue
        print(f"Downloading {bundle['repo']}/{name}", flush=True)
        local = Path(
            hf_hub_download(
                repo_id=bundle["repo"],
                filename=name,
                revision=bundle["revision"],
                local_dir=ROOT / bundle["directory"],
                force_download=path.exists(),
                token=False,
            )
        )
        if file_sha256(local) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}. Check the download and try again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify local files without network access"
    )
    args = parser.parse_args()
    if not args.check:
        download()
    print(f"Verified {len(check_assets())} files.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
