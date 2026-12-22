"""Decode one stereo recording into an isolated working directory."""

from __future__ import annotations

import csv
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MAX_SYNC_DT_S = 0.002  # Match cameras within 2 ms.
DEFAULT_VIDEO_TIMEOUT_MSEC = int(os.environ.get("OPENCV_VIDEO_TIMEOUT_MSEC", "600000"))

PackPaths = tuple[Path, Path, Path | None, Path | None]


def is_v2_session(path: Path) -> bool:
    root = Path(path)
    cam0, cam1 = root / "cam0", root / "cam1"
    if not cam0.is_dir() or not cam1.is_dir():
        return False
    for p in list(cam0.glob("*.jpg"))[:1] + list(cam0.glob("*.png"))[:1]:
        stem = p.stem
        if (cam1 / f"{stem}.jpg").is_file() or (cam1 / f"{stem}.png").is_file():
            return True
    return False


def _uniq_paths(xs: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _resolve_ts_csv(mp4: Path, *, side: str) -> Path | None:
    """Prefer a CSV with the video stem, then the recorder timestamp table."""
    sidecar = mp4.with_suffix(".csv")
    if sidecar.is_file():
        return sidecar
    named = mp4.parent / f"video_{side}_ts.csv"
    if named.is_file():
        return named
    return None


def discover_pack(input_dir: Path) -> PackPaths | None:
    """Find paired MP4s and optional timestamp tables in either naming convention."""
    input_dir = Path(input_dir)

    left_cam0 = input_dir / "video_left_cam0.mp4"
    right_cam1 = input_dir / "video_right_cam1.mp4"
    if left_cam0.is_file() and right_cam1.is_file():
        return (
            left_cam0,
            right_cam1,
            _resolve_ts_csv(left_cam0, side="left"),
            _resolve_ts_csv(right_cam1, side="right"),
        )

    left = _uniq_paths(
        sorted(input_dir.glob("video_*_left.mp4")) + sorted(input_dir.glob("*_left.mp4"))
    )
    right = _uniq_paths(
        sorted(input_dir.glob("video_*_right.mp4")) + sorted(input_dir.glob("*_right.mp4"))
    )
    left = [p for p in left if "right" not in p.name]
    if left and right:
        return (
            left[0],
            right[0],
            _resolve_ts_csv(left[0], side="left"),
            _resolve_ts_csv(right[0], side="right"),
        )

    left_loose = _uniq_paths(sorted(input_dir.glob("video_left*.mp4")))
    right_loose = _uniq_paths(sorted(input_dir.glob("video_right*.mp4")))
    if left_loose and right_loose:
        return (
            left_loose[0],
            right_loose[0],
            _resolve_ts_csv(left_loose[0], side="left"),
            _resolve_ts_csv(right_loose[0], side="right"),
        )
    return None


def read_video_csv(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "file_seq": int(float(r["file_seq"])),
                    "frame_index": int(float(r["frame_index"])),
                    "hw_timestamp_s": float(r["hw_timestamp_s"]),
                    "pc_timestamp_s": float(r["pc_timestamp_s"]),
                }
            )
    return rows


def pair_by_timestamp(
    left_rows: list[dict[str, float | int]],
    right_rows: list[dict[str, float | int]],
    *,
    max_dt_s: float = DEFAULT_MAX_SYNC_DT_S,
) -> list[tuple[int, int, int]]:
    """Return zero-based left and right video indices with the hardware timestamp in ns."""
    ts_r = np.asarray([float(r["hw_timestamp_s"]) for r in right_rows], dtype=np.float64)
    pairs: list[tuple[int, int, int]] = []
    used_r: set[int] = set()
    for lr in left_rows:
        t = float(lr["hw_timestamp_s"])
        j = int(np.searchsorted(ts_r, t))
        cands: list[tuple[float, int]] = []
        for jj in (j - 1, j, j + 1):
            if 0 <= jj < len(ts_r) and jj not in used_r:
                cands.append((abs(float(ts_r[jj]) - t), jj))
        if not cands:
            continue
        dt, jj = min(cands)
        if dt > max_dt_s:
            continue
        used_r.add(jj)
        ts_ns = int(round(t * 1e9))
        pairs.append((int(lr["file_seq"]) - 1, int(right_rows[jj]["file_seq"]) - 1, ts_ns))
    return pairs


def open_video_capture(
    path: Path | str,
    *,
    timeout_msec: int | None = None,
    retries: int = 3,
    retry_sleep_s: float = 2.0,
) -> cv2.VideoCapture:
    """Open a video with bounded FFmpeg timeouts and retries."""
    path = Path(path)
    msec = int(DEFAULT_VIDEO_TIMEOUT_MSEC if timeout_msec is None else timeout_msec)
    if msec < 0:
        msec = 0  # 0 = disable timeout (OpenCV interrupt callback)
    params = (
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        msec,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        msec,
    )
    last_err = ""
    for attempt in range(max(1, int(retries))):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
        if cap.isOpened():
            return cap
        cap.release()
        last_err = f"attempt {attempt + 1}/{retries} open failed"
        if attempt + 1 < retries:
            time.sleep(float(retry_sleep_s) * (attempt + 1))
    raise RuntimeError(f"failed to open video after {retries} tries: {path} ({last_err})")


def grab_at(cap: cv2.VideoCapture, target: int, cur: int) -> tuple[np.ndarray | None, int]:
    """Read forward to the requested frame to avoid inaccurate keyframe seeking."""
    if target < 0:
        return None, cur
    if target < cur:
        return None, cur
    if target == cur:
        return None, cur
    frame = None
    pos = cur
    while pos < target:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None, pos
        pos += 1
    return frame, pos


def _copy_pack_sidecars(
    pack_dir: Path, out_session: Path, *, vision_only=False, include_imu=True
) -> None:
    """Copy calibration and sensor streams and normalize the IMU filename."""
    imu_dst = out_session / "imu.csv"
    if include_imu and not imu_dst.is_file():
        if (pack_dir / "imu.csv").is_file():
            shutil.copy2(pack_dir / "imu.csv", imu_dst)
        elif (pack_dir / "ego_imu.csv").is_file():
            shutil.copy2(pack_dir / "ego_imu.csv", imu_dst)

    for name in (
        "calibration.json",
        "stereo_kb4.json",
        "T_cam_rig.json",
        "T_body_rig.json",
        "T_imu_cam.json",
        "basalt_calib.json",
        "image_geometry.json",
        "sync_offsets.json",
        "meta.json",
        "meta_data.json",
    ):
        src = pack_dir / name
        if src.is_file() and not (out_session / name).is_file():
            shutil.copy2(src, out_session / name)

    if not vision_only:
        copy_glove_streams(pack_dir, out_session)


def glove_streams(folder: Path):
    """Prefer canonical files. Never mix ambiguous recording timestamps."""
    for side in ("left", "right"):
        for kind in ("tactile", "emf_fingertips", "emf_skeleton"):
            tactile = kind == "tactile"
            name = f"tactile_raw_{side}.npz" if tactile else f"{kind}_{side}_raw.npz"
            exact = folder / name
            if exact.is_file():
                yield name, [exact]
                continue
            pattern = f"{side}_hand_data.npz" if tactile else f"{kind}_{side}_*.npz"
            yield name, sorted(p for p in folder.glob(pattern) if p.is_file())


def require_glove_input(folder: Path):
    """Reject recordings with no glove streams before decoding the videos."""
    if not any(files for _, files in glove_streams(folder)):
        raise ValueError(
            "NO_GLOVE_INPUT: tactile or EMF glove recordings are required. "
            "Use --vision-only for stereo video without glove data."
        )


def copy_glove_streams(folder: Path, session: Path):
    for name, candidates in glove_streams(folder):
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous glove input {name}: {[p.name for p in candidates]}")
        if candidates and not (session / name).exists():
            shutil.copy2(candidates[0], session / name)


def pack_to_session(
    pack_dir: Path,
    out_session: Path,
    *,
    jpeg_quality: int = 95,
    vision_only: bool = False,
    include_imu: bool = True,
    max_dt_s: float = DEFAULT_MAX_SYNC_DT_S,
) -> Path:
    """Decode by hardware timestamps, or by frame index for synchronized video-only input."""
    pack_dir = Path(pack_dir)
    out_session = Path(out_session)
    found = discover_pack(pack_dir)
    if found is None:
        raise FileNotFoundError(f"no left/right mp4 in {pack_dir}")
    left_mp4, right_mp4, left_csv, right_csv = found
    out_session.mkdir(parents=True, exist_ok=True)
    (out_session / "cam0").mkdir(exist_ok=True)
    (out_session / "cam1").mkdir(exist_ok=True)

    frames_csv = out_session / "frames.csv"
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    rows: list[tuple[str, int]] = []

    use_csv = left_csv is not None and right_csv is not None
    if vision_only and (left_csv is None) != (right_csv is None):
        raise ValueError("Provide timestamp CSVs for both eyes or neither")
    if (
        not vision_only
        and not use_csv
        and (any(pack_dir.glob("*_raw.npz")) or any(files for _, files in glove_streams(pack_dir)))
    ):
        raise ValueError(
            "Full multimodal packs require camera timestamp CSVs; relative video PTS cannot be aligned to absolute glove clocks"
        )
    if use_csv:
        left_rows = read_video_csv(left_csv)
        right_rows = read_video_csv(right_csv)
        pairs = pair_by_timestamp(left_rows, right_rows, max_dt_s=max_dt_s)

        cap0 = open_video_capture(left_mp4)
        cap1 = open_video_capture(right_mp4)
        cur0 = cur1 = -1
        out_i = 0
        try:
            for i0, i1, ts_ns in pairs:
                img0, cur0 = grab_at(cap0, i0, cur0)
                img1, cur1 = grab_at(cap1, i1, cur1)
                if img0 is None or img1 is None:
                    raise ValueError(
                        f"Stereo video truncated or undecodable at paired frames {i0}/{i1}"
                    )
                stem = f"frame_{out_i:06d}"
                for camera, image in (("cam0", img0), ("cam1", img1)):
                    if not cv2.imwrite(
                        str(out_session / camera / f"{stem}.jpg"), image, jpeg_params
                    ):
                        raise IOError(f"Failed to write extracted image: {stem}/{camera}")
                rows.append((stem, int(ts_ns)))
                out_i += 1
        finally:
            cap0.release()
            cap1.release()
    else:
        cap0 = open_video_capture(left_mp4)
        cap1 = open_video_capture(right_mp4)
        fps = float(cap0.get(cv2.CAP_PROP_FPS) or 0)
        if vision_only and (
            not np.isfinite(fps)
            or fps <= 1e-3
            or not np.isclose(fps, cap1.get(cv2.CAP_PROP_FPS), rtol=1e-4)
        ):
            cap0.release()
            cap1.release()
            raise ValueError("Missing or different stereo frame rates require timestamp CSVs")
        if fps <= 1e-3:
            fps = 30.0
        i = 0
        try:
            while True:
                ok0, img0 = cap0.read()
                ok1, img1 = cap1.read()
                if vision_only and ok0 != ok1:
                    raise ValueError("Unequal stereo video lengths require timestamp CSVs")
                if not ok0 or not ok1:
                    break
                stem = f"frame_{i:06d}"
                cv2.imwrite(str(out_session / "cam0" / f"{stem}.jpg"), img0, jpeg_params)
                cv2.imwrite(str(out_session / "cam1" / f"{stem}.jpg"), img1, jpeg_params)
                ts_ns = int(round(i * 1e9 / fps))
                rows.append((stem, ts_ns))
                i += 1
        finally:
            cap0.release()
            cap1.release()

    with frames_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "timestamp_ns", "host_recv_us"])
        host_by_stamp = (
            {
                int(round(float(r["hw_timestamp_s"]) * 1e9)): int(
                    round(float(r["pc_timestamp_s"]) * 1e6)
                )
                for r in left_rows
            }
            if use_csv
            else {}
        )
        w.writerows((stem, stamp, host_by_stamp.get(stamp, stamp // 1000)) for stem, stamp in rows)

    _copy_pack_sidecars(pack_dir, out_session, vision_only=vision_only, include_imu=include_imu)
    return out_session
