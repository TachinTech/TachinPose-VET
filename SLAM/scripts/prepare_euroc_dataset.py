#!/usr/bin/env python3
"""Fast converter: slam-fisheye session (cam0/cam1 + IMU) -> Basalt EuRoC layout."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CAM0_NAMES = ("cam0", "left", "cam_left", "left_fisheye")
CAM1_NAMES = ("cam1", "right", "cam_right", "right_fisheye")
IMU_NAMES = ("imu.csv", "imu.jsonl", "imu.jsonl.gz")
FRAME_TS_NAMES = ("frames.csv", "timestamps.csv", "sync.csv", "sync.jsonl")


def _list_images(folder: Path) -> List[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files.sort(key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f"No images in {folder}")
    return files


def _stem_key(path: Path) -> str:
    return path.stem


def _pair_stereo(left_dir: Path, right_dir: Path) -> List[Tuple[Path, Path]]:
    left_map = {_stem_key(p): p for p in _list_images(left_dir)}
    right_map = {_stem_key(p): p for p in _list_images(right_dir)}
    common = sorted(set(left_map) & set(right_map))
    if not common:
        raise RuntimeError(f"No stereo pairs between {left_dir} and {right_dir}")
    return [(left_map[k], right_map[k]) for k in common]


def _find_first(scene_dir: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        p = scene_dir / name
        if p.is_dir():
            return p
    return None


def _find_imu(scene_dir: Path) -> Path:
    for name in IMU_NAMES:
        p = scene_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"No IMU file in {scene_dir} (expected one of {IMU_NAMES})")


def _find_frames_csv(scene_dir: Path) -> Optional[Path]:
    for name in FRAME_TS_NAMES:
        p = scene_dir / name
        if p.is_file():
            return p
    return None


def resolve_tachin_scene(scene_dir: Path) -> Tuple[Path, Path, Path, Optional[Path], dict]:
    meta_path = scene_dir / "meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cam0 = scene_dir / str(meta.get("cam0_dir", "cam0"))
    cam1 = scene_dir / str(meta.get("cam1_dir", "cam1"))
    if not cam0.is_dir():
        cam0 = _find_first(scene_dir, CAM0_NAMES)
    if not cam1.is_dir():
        cam1 = _find_first(scene_dir, CAM1_NAMES)
    if cam0 is None or cam1 is None:
        raise FileNotFoundError(f"Missing cam0/cam1 (or left/right) under {scene_dir}")

    imu_name = meta.get("imu_file")
    imu = scene_dir / imu_name if imu_name else _find_imu(scene_dir)
    frames = _find_frames_csv(scene_dir)
    return cam0, cam1, imu, frames, meta


def _is_numeric_token(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _load_timestamps_csv(path: Path, pairs: Sequence[Tuple[Path, Path]]) -> List[int]:
    mapping: Dict[str, int] = {}
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 2:
                continue
            # Skip header rows like: stem,timestamp_ns
            if not _is_numeric_token(row[1]):
                continue
            mapping[Path(row[0]).stem] = int(float(row[1]))
    ts: List[int] = []
    for left, _ in pairs:
        key = _stem_key(left)
        if key not in mapping:
            raise KeyError(f"Missing timestamp for {left.name} in {path}")
        ts.append(mapping[key])
    return ts


def _load_timestamps_jsonl(path: Path, pairs: Sequence[Tuple[Path, Path]]) -> List[int]:
    mapping: Dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ts_ns = rec.get("frame_ts_ns") or rec.get("timestamp_ns") or rec.get("ts_ns")
            if ts_ns is None and "ts_ms" in rec:
                ts_ns = int(float(rec["ts_ms"]) * 1e6)
            if ts_ns is None:
                continue
            name = rec.get("cam0") or rec.get("left") or rec.get("filename")
            if name is None and "frame" in rec:
                mapping[str(rec["frame"])] = int(ts_ns)
                continue
            mapping[Path(str(name)).stem] = int(ts_ns)
    ts: List[int] = []
    for left, _ in pairs:
        key = _stem_key(left)
        if key not in mapping:
            raise KeyError(f"Missing timestamp for {left.name} in {path}")
        ts.append(mapping[key])
    return ts


def _infer_timestamps(pairs: Sequence[Tuple[Path, Path]], fps: float, t0_ns: int) -> List[int]:
    dt = int(round(1e9 / fps))
    return [t0_ns + i * dt for i in range(len(pairs))]


def _parse_imu_row(row: Sequence[str]) -> Tuple[int, np.ndarray, np.ndarray]:
    ts = int(float(row[0]))
    gyro = np.asarray(row[1:4], dtype=np.float64)
    accel = np.asarray(row[4:7], dtype=np.float64)
    return ts, gyro, accel


def _load_imu_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts_list: List[int] = []
    gyro_list: List[np.ndarray] = []
    accel_list: List[np.ndarray] = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            # Skip header rows like: timestamp_ns,gyro_x,...
            if not _is_numeric_token(row[0]):
                continue
            ts, gyro, accel = _parse_imu_row(row)
            ts_list.append(ts)
            gyro_list.append(gyro)
            accel_list.append(accel)
    if not ts_list:
        raise RuntimeError(f"No IMU rows in {path}")
    order = np.argsort(ts_list)
    ts = np.asarray(ts_list, dtype=np.int64)[order]
    gyro = np.stack([gyro_list[i] for i in order], axis=0)
    accel = np.stack([accel_list[i] for i in order], axis=0)
    return ts, gyro, accel


def _load_imu_jsonl(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts_list: List[int] = []
    gyro_list: List[List[float]] = []
    accel_list: List[List[float]] = []
    opener = open
    if str(path).endswith(".gz"):
        import gzip

        opener = gzip.open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ts_ns = rec.get("ts_ns") or rec.get("timestamp_ns") or rec.get("t_ns")
            if ts_ns is None and "ts_ms" in rec:
                ts_ns = int(float(rec["ts_ms"]) * 1e6)
            if ts_ns is None:
                continue
            if "gyro" in rec and "accel" in rec:
                gyro = rec["gyro"]
                accel = rec["accel"]
            else:
                gyro = [rec["gx"], rec["gy"], rec["gz"]]
                accel = [rec["ax"], rec["ay"], rec["az"]]
            ts_list.append(int(ts_ns))
            gyro_list.append([float(x) for x in gyro[:3]])
            accel_list.append([float(x) for x in accel[:3]])
    if not ts_list:
        raise RuntimeError(f"No IMU samples in {path}")
    order = np.argsort(ts_list)
    ts = np.asarray(ts_list, dtype=np.int64)[order]
    gyro = np.asarray(gyro_list, dtype=np.float64)[order]
    accel = np.asarray(accel_list, dtype=np.float64)[order]
    return ts, gyro, accel


def _load_imu(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix == ".csv":
        return _load_imu_csv(path)
    return _load_imu_jsonl(path)


def _link_or_copy(src: Path, dst: Path, use_symlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if use_symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def _materialize_pair(
    item: Tuple[int, Path, Path, int, Path, Path, bool],
) -> Tuple[int, str]:
    idx, left, right, ts, dst0, dst1, use_symlink = item
    name = f"{ts:019d}{left.suffix.lower()}"
    out0 = dst0 / name
    out1 = dst1 / name
    _link_or_copy(left, out0, use_symlink)
    _link_or_copy(right, out1, use_symlink)
    return idx, name


def _write_cam_csv(path: Path, timestamps: Sequence[int], filenames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write("#timestamp [ns],filename\n")
        for ts, name in zip(timestamps, filenames):
            f.write(f"{ts},{name}\n")


def _write_imu_csv(path: Path, ts: np.ndarray, gyro: np.ndarray, accel: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(
            "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        )
        for i in range(len(ts)):
            g = gyro[i]
            a = accel[i]
            f.write(f"{int(ts[i])},{g[0]},{g[1]},{g[2]},{a[0]},{a[1]},{a[2]}\n")


def prepare_euroc_dataset(
    left_dir: Path,
    right_dir: Path,
    imu_path: Path,
    output_dir: Path,
    *,
    timestamps_path: Optional[Path] = None,
    fps: float = 30.0,
    t0_ns: int = 0,
    symlink: bool = True,
    max_frames: int = 0,
    workers: int = 0,
    skip_existing: bool = True,
) -> Path:
    pairs = _pair_stereo(left_dir, right_dir)
    if max_frames > 0:
        pairs = pairs[:max_frames]

    if timestamps_path is not None:
        if timestamps_path.suffix == ".jsonl":
            timestamps = _load_timestamps_jsonl(timestamps_path, pairs)
        else:
            timestamps = _load_timestamps_csv(timestamps_path, pairs)
    else:
        timestamps = _infer_timestamps(pairs, fps=fps, t0_ns=t0_ns)

    imu_ts, imu_gyro, imu_accel = _load_imu(imu_path)

    euroc_root = output_dir / "mav0"
    cam0_data = euroc_root / "cam0" / "data"
    cam1_data = euroc_root / "cam1" / "data"
    cam0_data.mkdir(parents=True, exist_ok=True)
    cam1_data.mkdir(parents=True, exist_ok=True)

    if skip_existing and (euroc_root / "cam0" / "data.csv").is_file():
        with (euroc_root / "cam0" / "data.csv").open() as f:
            existing_count = sum(1 for line in f if line.strip() and not line.startswith("#"))
        if existing_count >= len(pairs):
            print(f"[skip] EuRoC already prepared ({existing_count} frames) in {output_dir}")
            _write_imu_csv(euroc_root / "imu0" / "data.csv", imu_ts, imu_gyro, imu_accel)
            return output_dir

    n_workers = workers if workers > 0 else min(32, (os.cpu_count() or 4) * 2)
    jobs = [
        (i, left, right, timestamps[i], cam0_data, cam1_data, symlink)
        for i, (left, right) in enumerate(pairs)
    ]
    names: List[Optional[str]] = [None] * len(pairs)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_materialize_pair, job) for job in jobs]
        for fut in as_completed(futures):
            idx, name = fut.result()
            names[idx] = name

    cam_names = [n for n in names if n is not None]
    _write_cam_csv(euroc_root / "cam0" / "data.csv", timestamps, cam_names)
    _write_cam_csv(euroc_root / "cam1" / "data.csv", timestamps, cam_names)
    _write_imu_csv(euroc_root / "imu0" / "data.csv", imu_ts, imu_gyro, imu_accel)

    manifest = {
        "format": "euroc",
        "layout": "slam-fisheye-session",
        "num_frames": len(pairs),
        "num_imu_samples": int(len(imu_ts)),
        "symlink": symlink,
        "cam0_dir": str(left_dir.resolve()),
        "cam1_dir": str(right_dir.resolve()),
        "imu_file": str(imu_path.resolve()),
        "image_t0_ns": int(timestamps[0]),
        "image_t1_ns": int(timestamps[-1]),
        "imu_t0_ns": int(imu_ts[0]),
        "imu_t1_ns": int(imu_ts[-1]),
    }
    (output_dir / "slam_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def prepare_from_scene(
    scene_dir: Path,
    output_dir: Optional[Path] = None,
    **kwargs,
) -> Path:
    cam0, cam1, imu, frames, meta = resolve_tachin_scene(scene_dir)
    out = output_dir or (scene_dir / "euroc")
    fps = float(meta.get("fps", kwargs.pop("fps", 30.0)))
    if kwargs.get("timestamps_path") is None:
        kwargs["timestamps_path"] = frames
    return prepare_euroc_dataset(cam0, cam1, imu, out, fps=fps, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast EuRoC export for Tachin stereo fisheye + IMU."
    )
    parser.add_argument(
        "--scene-dir", type=Path, default=None, help="Tachin scene root (auto cam0/cam1/imu)"
    )
    parser.add_argument("--left-dir", type=Path, default=None, help="Override cam0/left dir")
    parser.add_argument("--right-dir", type=Path, default=None, help="Override cam1/right dir")
    parser.add_argument("--imu", type=Path, default=None, help="IMU csv/jsonl path")
    parser.add_argument("--output-dir", type=Path, default=None, help="EuRoC output root")
    parser.add_argument("--timestamps", type=Path, default=None, help="frames.csv or sync.jsonl")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--t0-ns", type=int, default=0)
    parser.add_argument(
        "--copy", action="store_true", help="Copy files instead of symlink (slower)"
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--workers", type=int, default=0, help="Parallel workers for file materialization"
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if output exists")
    args = parser.parse_args()

    if args.scene_dir is not None:
        out = prepare_from_scene(
            args.scene_dir,
            output_dir=args.output_dir,
            timestamps_path=args.timestamps,
            fps=args.fps,
            t0_ns=args.t0_ns,
            symlink=not args.copy,
            max_frames=args.max_frames,
            workers=args.workers,
            skip_existing=not args.force,
        )
    else:
        if not args.left_dir or not args.right_dir or not args.imu or not args.output_dir:
            parser.error("Provide --scene-dir OR (--left-dir, --right-dir, --imu, --output-dir)")
        out = prepare_euroc_dataset(
            args.left_dir,
            args.right_dir,
            args.imu,
            args.output_dir,
            timestamps_path=args.timestamps,
            fps=args.fps,
            t0_ns=args.t0_ns,
            symlink=not args.copy,
            max_frames=args.max_frames,
            workers=args.workers,
            skip_existing=not args.force,
        )

    print(f"EuRoC dataset: {out}")
    print(f"  cam0: {out / 'mav0/cam0/data.csv'}")
    print(f"  imu:  {out / 'mav0/imu0/data.csv'}")


if __name__ == "__main__":
    main()
