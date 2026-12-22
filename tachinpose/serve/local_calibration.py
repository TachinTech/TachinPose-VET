"""Strict Local calibration selection. All transforms map source to destination in metres."""

import csv
import json
from pathlib import Path

import numpy as np

from ..provenance import file_sha256
from .calibration import stereo_size
from .metadata_calibration import (
    FLASH_PATH,
    MissingCalibrationField,
    _mapping,
    _transform,
    build_flash_bundle,
    install_session_calibration,
    parse_geometry,
    read_flash_geometry,
)

MODES = ("auto", "camera", "world")
LEGACY = (
    "stereo_kb4.json",
    "T_cam_rig.json",
    "T_imu_cam.json",
    "T_body_rig.json",
    "basalt_calib.json",
)


def read_local_geometry(path):
    """Accept one stereo_kb4-style JSON, with an optional camera-to-IMU transform."""
    spec = _mapping(json.loads(path.read_text()), path.name)
    if spec.get("model") != "kb4":
        raise ValueError(f"{path.name}: model must be kb4")
    if spec.get("units", "meters") not in ("m", "meters"):
        raise ValueError(f"{path.name}: translations must be in meters")
    candidate = dict(spec)
    for key in ("cam0_intrinsics", "cam1_intrinsics"):
        values = _mapping(spec.get(key), key)
        candidate[key] = dict(
            values,
            distortion_model="kb4",
            coefficients=values,
            image_transform={"output_size": spec.get("resolution")},
        )
    try:
        return parse_geometry(candidate, {}, spec, require_imu=False)
    except MissingCalibrationField as exc:
        raise ValueError(
            f"{path.name}: missing {exc.args[0].replace('flash_candidate.', '')}"
        ) from exc


def geometry_source(folder):
    """Never combine a partial user calibration with an unrelated factory calibration."""
    custom = folder / "calibration.json"
    if custom.is_file():
        return "calibration_json", read_local_geometry(custom)
    try:
        return "recording_flash", read_flash_geometry(folder / "meta_data.json", require_imu=False)
    except MissingCalibrationField as exc:
        if not all((folder / name).is_file() for name in LEGACY):
            raise ValueError(
                f"Missing stereo calibration ({exc.args[0]}). Supply calibration.json "
                "with resolution, KB4 intrinsics for both cameras and T_cam1_cam0."
            ) from exc
    # Preserve all user-supplied VIO settings and the original rig convention.
    stereo = json.loads((folder / LEGACY[0]).read_text())
    rig = json.loads((folder / LEGACY[1]).read_text())
    imu = json.loads((folder / LEGACY[2]).read_text())
    body = json.loads((folder / LEGACY[3]).read_text())
    a, b = [_transform(rig.get(f"T_cam{i}_rig"), f"T_cam{i}_rig") for i in range(2)]
    ti = _transform(imu.get("T_imu_cam0"), "T_imu_cam0")
    # Historical recordings may use a tracked body frame distinct from the IMU.
    _transform(body.get("T_body_rig"), "T_body_rig")
    if "T_imu_cam0" in rig and not np.allclose(rig["T_imu_cam0"], ti, atol=1e-5):
        raise ValueError("Inconsistent T_cam_rig.json and T_imu_cam.json")
    relative = np.linalg.solve(b, a)
    if np.linalg.norm(relative[:3, 3]) <= 0:
        raise ValueError("Stereo baseline must be positive")
    return "session_files", dict(
        T_imu_cam0=ti, T_cam1_cam0=relative, resolution=stereo["resolution"], provenance={}
    )


def select_mode(requested, geometry, imu_path, *, stamps=None):
    if requested not in MODES:
        raise ValueError(f"Unknown inference mode {requested!r}")
    missing = []
    if geometry["T_imu_cam0"] is None:
        missing.append("T_imu_cam0")
    if not imu_path.is_file() or not imu_path.stat().st_size:
        missing.append("ego_imu.csv or imu.csv")
    if not missing and stamps is not None:
        try:
            with imu_path.open() as stream:
                rows = csv.reader(stream)
                next(rows, None)
                first = last = None
                for row in rows:
                    if not row:
                        continue
                    t = int(row[0])
                    if len(row) < 7 or not np.isfinite(np.asarray(row[1:7], float)).all():
                        raise ValueError("invalid gyro/accel")
                    if last is not None and t < last:
                        raise ValueError("timestamps must be sorted")
                    if first is None:
                        first = t
                    last = t
            if first is None or last <= first or first > stamps[-1] or last < stamps[0]:
                missing.append("IMU samples overlapping the stereo timestamps")
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"Invalid IMU CSV: {exc}") from exc
    if missing and requested == "world":
        raise ValueError("world requires " + " and ".join(missing))
    mode = "camera" if requested == "camera" or missing else "world"
    return mode, missing


def install_local_calibration(session, requested, stamps, defaults, basalt):
    source, geometry = geometry_source(session)
    mode, missing = select_mode(requested, geometry, session / "imu.csv", stamps=stamps)
    provenance = geometry["provenance"]
    warnings = []
    if provenance.get("serial_match") is False:
        warnings.append("serial_match=false")
    if provenance.get("status") == "candidate":
        warnings.append("status=candidate")
    if source != "session_files":
        actual = stereo_size(session)
        if geometry["resolution"] != actual:
            raise ValueError(
                f"Calibration {geometry['resolution']} differs from decoded video {actual}. "
                "Supply intrinsics for the actual video resolution."
            )
    info = dict(source=source, warnings=warnings)
    if source == "recording_flash":
        info.update(
            field=FLASH_PATH,
            device=geometry["device"],
            flash_provenance=provenance,
            metadata_sha256=file_sha256(session / "meta_data.json"),
        )
    elif source == "calibration_json":
        info["input_sha256"] = file_sha256(session / "calibration.json")
    if source == "recording_flash" and mode == "world":
        info = install_session_calibration(session, defaults, basalt)
    else:
        if warnings:
            print("[warning] UNVERIFIED_CALIBRATION: " + ", ".join(warnings), flush=True)
        if source == "session_files":
            info.update(files=list(LEGACY), rig_frame="session_rig")
        else:
            info["rig_frame"] = "cam0"
            if mode == "world":
                bundle = build_flash_bundle(
                    geometry,
                    json.loads(Path(basalt).read_text()),
                    camera_to_rig=np.eye(4),
                    body_from_rig=geometry["T_imu_cam0"],
                    imu_settings="neutral",
                )
                info.update(
                    body_frame="recording_imu",
                    basalt_imu_settings={
                        "bias_calibration": "zero",
                        "cam_time_offset_ns": 0,
                        "noise_and_update_rate": "platform_defaults",
                    },
                )
            else:
                rig = dict(
                    T_cam0_rig=np.eye(4).tolist(), T_cam1_rig=geometry["T_cam0_cam1"].tolist()
                )
                if not missing:
                    rig["T_imu_cam0"] = geometry["T_imu_cam0"].tolist()
                bundle = {
                    "stereo_kb4.json": dict(
                        model="kb4",
                        resolution=geometry["resolution"],
                        cam0_intrinsics=geometry["intrinsics"][0],
                        cam1_intrinsics=geometry["intrinsics"][1],
                        T_cam1_cam0=geometry["T_cam1_cam0"].tolist(),
                    ),
                    "T_cam_rig.json": rig,
                }
            for name, content in bundle.items():
                (session / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    info.update(
        baseline_m=float(np.linalg.norm(geometry["T_cam1_cam0"][:3, 3])), imu_missing=missing
    )
    if missing:
        print("[calibration] IMU disabled: " + ", ".join(missing), flush=True)
    print(f"[calibration] {source} -> {mode}", flush=True)
    return mode, info
