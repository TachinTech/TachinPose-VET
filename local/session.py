"""Adapt a recorder session to the TachinPose command line and LeRobot export."""
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tachinpose.serve.ingest import discover_pack, glove_streams, pair_by_timestamp, read_video_csv
from tachinpose.serve.local_calibration import LEGACY, geometry_source, select_mode

OPTIONAL = ("calibration.json", "meta_data.json", "segment_info.json", "sync_offsets.json", "image_geometry.json")


def relative_path(root, value):
    name = Path(value)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Choose a folder under the input root")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path outside the mount")
    return path


def session_candidate(names):
    return "video_left_ts.csv" in names or any(
        name.endswith(".mp4") and ("left" in name or "right" in name) for name in names
    )


def session_files(folder, root, mode="auto"):
    files, missing = {}, []

    def add(name, file):
        if file is None or not file.is_file():
            missing.append(name)
        elif not file.resolve().is_relative_to(root):
            missing.append(f"{name} (link outside the input root)")
        elif file.stat().st_size == 0:
            missing.append(f"{name} (empty file)")
        else:
            files[name] = file.resolve()

    def select(name, *candidates):
        exact = folder / name
        if exact.is_file():
            add(name, exact)
        elif len(candidates) == 1:
            add(name, candidates[0])
        elif len(candidates) > 1:
            missing.append(f"{name} (multiple candidates)")
        else:
            add(name, None)

    stereo = discover_pack(folder) or (None,) * 4
    for name, file in zip(
        ("video_left_cam0.mp4", "video_right_cam1.mp4", "video_left_ts.csv", "video_right_ts.csv"), stereo
    ):
        if mode == "vision" and name.endswith(".csv") and stereo[2:] == (None, None):
            continue
        add(name, file)
    if mode != "vision":
        if (folder / "ego_imu.csv").is_file() or (folder / "imu.csv").is_file():
            select("ego_imu.csv", *(p for p in (folder / "imu.csv",) if p.is_file()))
        for name, candidates in glove_streams(folder):
            select(name, *candidates)
    for name in (*OPTIONAL, *LEGACY):
        if (folder / name).is_file():
            add(name, folder / name)

    return files, missing


def preview_mode(folder, files, mode):
    # Called only after session_files has checked all candidate paths.
    _, geometry = geometry_source(folder)
    if mode == "vision":
        return mode
    resolved, _ = select_mode(mode, geometry, files.get("ego_imu.csv", folder/"ego_imu.csv"))
    return resolved


def stage_files(files, stage):
    stage.mkdir()
    for name, source in files.items():
        (stage / name).symlink_to(source)
    metadata = stage / "meta_data.json"
    if not metadata.exists():
        metadata.write_text("{}\n")


def stereo_pairs(stage):
    rows = [read_video_csv(stage / f"video_{side}_ts.csv") for side in ("left", "right")]
    for eye in rows:
        if any(row["file_seq"] < 1 or not math.isfinite(row["hw_timestamp_s"])
               or not math.isfinite(row["pc_timestamp_s"]) for row in eye) or any(
            a["file_seq"] >= b["file_seq"] or a["hw_timestamp_s"] >= b["hw_timestamp_s"]
            for a, b in zip(eye, eye[1:])
        ):
            raise ValueError("Video timestamps and file_seq must increase strictly")
    pairs = pair_by_timestamp(*rows)
    if pairs and pairs[0][2] < 1_000_000_000_000_000_000:
        raise ValueError("Glove fusion requires absolute camera timestamps")
    if len(pairs) < 2:
        raise ValueError("Fewer than two stereo pairs. Check both timestamp tables.")
    return pairs


def run_pipeline(stage, work, log, mode="auto"):
    """Run the same public entry point as command-line users in an isolated process."""
    cli = Path(__file__).resolve().parents[1] / "infer.py"
    args = [sys.executable, str(cli), "--input", str(stage), "--output", str(work)]
    if mode == "vision":
        args.append("--vision-only")
    else:
        args.extend(["--mode", mode])
    if os.getenv("EXPORT_MESH") == "1":
        args.append("--mesh")
    proc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Inference failed (exit {proc.returncode}). See the job log.")
    meta = json.loads((work / "infer_meta.json").read_text())
    meta["local_input"] = {"stereo_pairs": meta["n_frames"], "sync_offsets": (stage / "sync_offsets.json").exists()}
    (stage / "infer_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if meta["mode"] == "world":
        (stage / "WorldPose.npz").symlink_to(work / "WorldPose.npz")
    return meta


def export_episode(stage, dest, pairs, task, log):
    pair_file = stage.parent / "stereo_pairs.json"
    pair_file.write_text(json.dumps(pairs))
    proc = subprocess.run(
        ["/usr/local/bin/tachin-lerobot-local", "-input", str(stage), "-output", str(dest),
         "-task", task, "-pairs", str(pair_file)],
        stdout=log, stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LeRobot export failed (exit {proc.returncode}). See the job log.")
    for name in ("sync_offsets.json", "image_geometry.json", "calibration.json"):
        if (stage / name).is_file():
            shutil.copy2(stage / name, dest / "meta" / name)
    # Keep the exact source-frame indices for reproducibility without changing the LeRobot schema.
    with (dest / "meta" / "stereo_pairs.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(("cam0_frame_index", "cam1_frame_index", "timestamp_ns"))
        table.writerows(pairs)
