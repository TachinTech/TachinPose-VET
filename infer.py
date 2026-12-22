"""Offline TachinPose-VET reconstruction of one synchronized stereo session."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party/GEM-X"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One extracted session directory")
    parser.add_argument(
        "--output",
        type=Path,
        help="New directory (default: sibling <session>_pose or <session>_vision)",
    )
    parser.add_argument("--mode", choices=("auto", "camera", "world"), default="auto")
    parser.add_argument(
        "--vision-only",
        action="store_true",
        help="Use only stereo images for hand pose. Defaults to camera coordinates. "
        "Explicit world mode uses IMU for SLAM only.",
    )
    parser.add_argument("--mesh", action="store_true", help="Also save per-hand camera meshes")
    parser.add_argument("--device", default=os.getenv("DEVICE", "cuda:0"))
    args = parser.parse_args()
    src = args.input.resolve()
    suffix = "_vision" if args.vision_only else "_pose"
    dest = (args.output or src.with_name(src.name + suffix)).resolve()
    if not src.is_dir() or dest.is_relative_to(src) or dest.exists():
        parser.error("Use an extracted input session and a new output directory outside it.")
    # Container users mapped by numeric UID may have no passwd entry for PyTorch.
    os.environ.setdefault("USER", str(os.getuid()))
    from tachinpose_v17.serve.pipeline import Runtime
    from tachinpose_v17.serve.local_calibration import geometry_source, select_mode
    from tachinpose_v17.serve.ingest import require_glove_input

    if not args.vision_only:
        require_glove_input(src)
    _, geometry = geometry_source(src)
    imu = src / "imu.csv"
    select_mode(args.mode, geometry, imu if imu.is_file() else src / "ego_imu.csv")
    defaults = ROOT / "configs/calib/rig"
    cfg = dict(
        mode=args.mode,
        vision_only=args.vision_only,
        device=args.device,
        amp="fp32",
        pose_calib_dir=str(defaults),
        basalt_calib=str(defaults / "basalt_calib.json"),
    )
    os.environ["EXPORT_MESH"] = "1" if args.mesh else "0"
    # Model bundles and detector assets are resolved relative to the source root.
    os.chdir(ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".vet-") as tmp:
        work = Path(tmp) / "work"
        meta = Runtime().process(src, work, cfg)
        results = Path(tmp) / "results"
        results.mkdir()
        for name in (meta["pose_file"], "infer_meta.json", "meshes"):
            if (work / name).exists():
                (work / name).rename(results / name)
        if dest.exists():
            raise FileExistsError(dest)
        results.rename(dest)
    print(
        json.dumps(
            dict(
                output=str(dest),
                **{
                    k: meta[k]
                    for k in (
                        "mode",
                        "vision_only",
                        "pose_file",
                        "n_frames",
                        "n_left",
                        "n_right",
                        "slam_valid_frames",
                    )
                },
            )
        )
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
