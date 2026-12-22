"""Validate recording-time flash calibration without guessing pixel transforms.

Top-level flash matrices are meters, T_destination_source. Intrinsics already
refer to image_transform.output_size; its crop/scale must not be applied twice.
"""

import json
from pathlib import Path

import numpy as np

from ..provenance import file_sha256


FLASH_PATH = "camera.calibration.flash_candidate"


class MissingCalibrationField(KeyError):
    """A missing/null field may trigger the explicitly selected fallback policy."""


def _required(obj, key, context):
    if key not in obj or obj[key] is None:
        raise MissingCalibrationField(f"{context}.{key}")
    return obj[key]


def _mapping(value, context):
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    return value


def _numbers(value, shape, context):
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError("Expected JSON numbers")
        array = array.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{context} must be finite with shape {shape}")
    return array


def _transform(value, context):
    transform = _numbers(value, (4, 4), context)
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError(f"{context} must be a rigid transform (meters)")
    return transform


def read_flash_geometry(metadata_path, *, require_imu=True):
    """Read the normalized geometry; missing and invalid inputs stay distinct."""
    path = Path(metadata_path)
    if not path.exists():
        raise MissingCalibrationField("meta_data.json")
    metadata = _mapping(json.loads(path.read_text()), "meta_data")
    # Older metadata may use scalar values at these paths. It cannot contain a
    # flash candidate. Once the candidate is present, validate its own schema.
    camera = _required(metadata, "camera", "meta_data")
    if not isinstance(camera, dict):
        raise MissingCalibrationField(FLASH_PATH)
    calibration = _required(camera, "calibration", "camera")
    if not isinstance(calibration, dict):
        raise MissingCalibrationField(FLASH_PATH)
    candidate = _mapping(
        _required(calibration, "flash_candidate", "camera.calibration"), "flash_candidate"
    )
    return parse_geometry(candidate, camera, calibration, require_imu=require_imu)


def parse_geometry(candidate, camera, calibration, *, require_imu):
    channels = _mapping(camera.get("channels") or {}, "camera.channels")
    intrinsics, sizes = [], []
    for i in range(2):
        key = f"cam{i}_intrinsics"
        raw = _mapping(_required(candidate, key, "flash_candidate"), key)
        if str(_required(raw, "distortion_model", key)).lower() != "kb4":
            raise ValueError(f"{key}.distortion_model must be kb4")
        coefficients = _mapping(_required(raw, "coefficients", key), f"{key}.coefficients")
        values = {
            k: float(_numbers(_required(raw, k, key), (), f"{key}.{k}"))
            for k in ("fx", "fy", "cx", "cy")
        }
        values.update(
            {
                k: float(_numbers(_required(coefficients, k, key), (), f"{key}.{k}"))
                for k in ("k1", "k2", "k3", "k4")
            }
        )
        if values["fx"] <= 0 or values["fy"] <= 0:
            raise ValueError(f"{key} focal lengths must be positive")
        channel = _mapping(channels.get(f"cam{i}") or {}, f"camera.channels.cam{i}")
        profile = _mapping(channel.get("profile") or {}, f"cam{i}.profile")
        profile_size = [profile.get("width"), profile.get("height")]
        size = None
        if all(value is not None for value in profile_size):
            size = _numbers(profile_size, (2,), f"cam{i}.profile size")
        # Exported intrinsics are already adapted. Validate the record, do not
        # subtract crop_origin again, even if the source was 1600x1300.
        if raw.get("image_transform") is not None:
            image = _mapping(raw["image_transform"], f"{key}.image_transform")
            output = _numbers(_required(image, "output_size", key), (2,), "image output_size")
            if size is not None and not np.array_equal(size, output):
                raise ValueError(f"{key} output_size differs from stream profile")
            size = output
        if size is None:
            raise MissingCalibrationField(
                f"{key}.image_transform.output_size or cam{i}.profile size"
            )
        if (size <= 0).any() or not np.equal(size, np.floor(size)).all():
            raise ValueError("Camera dimensions must be positive integers")
        intrinsics.append(values)
        sizes.append(size.astype(int).tolist())
    if sizes[0] != sizes[1]:
        raise ValueError("Stereo stream resolutions differ")
    T10 = _transform(_required(candidate, "T_cam1_cam0", "flash_candidate"), "T_cam1_cam0")
    T01 = np.linalg.inv(T10)
    if candidate.get("T_cam0_cam1") is not None:
        supplied = _transform(candidate["T_cam0_cam1"], "T_cam0_cam1")
        if not np.allclose(supplied, T01, atol=1e-6):
            raise ValueError("Stereo transforms are not mutual inverses")
    Ti0 = None
    if require_imu or candidate.get("T_imu_cam0") is not None:
        Ti0 = _transform(_required(candidate, "T_imu_cam0", "flash_candidate"), "T_imu_cam0")
    baseline = float(np.linalg.norm(T10[:3, 3]))
    if baseline <= 0:
        raise ValueError("Stereo baseline must be positive")
    if candidate.get("baseline_m") is not None:
        supplied = float(_numbers(candidate["baseline_m"], (), "baseline_m"))
        if not np.isclose(supplied, baseline, rtol=1e-4, atol=1e-6):
            raise ValueError("baseline_m disagrees with stereo transform")
    return dict(
        intrinsics=intrinsics,
        resolution=sizes[0],
        T_cam1_cam0=T10,
        T_cam0_cam1=T01,
        T_imu_cam0=Ti0,
        baseline_m=baseline,
        provenance={
            k: calibration.get(k) for k in ("captured_at_utc", "serial_match", "status", "issues")
        },
        device=camera.get("device", {}),
    )


def build_flash_bundle(geometry, basalt_defaults, *, camera_to_rig, body_from_rig, imu_settings):
    """Compose consistent pose/VIO files under an explicitly chosen frame policy.

    This is pure construction: callers select policy and write only into the
    task's isolated working session, never into the uploaded recording.
    """
    import copy
    from scipy.spatial.transform import Rotation

    A = _transform(camera_to_rig, "camera_to_rig")
    B = _transform(body_from_rig, "body_from_rig")
    Ti0 = geometry["T_imu_cam0"]
    Ti1 = Ti0 @ geometry["T_cam0_cam1"]
    if not np.allclose(B @ A, Ti0, atol=1e-6):
        raise ValueError("rig/body registration is inconsistent with metadata T_imu_cam0")
    stereo = dict(
        model="kb4",
        resolution=geometry["resolution"],
        cam0_intrinsics=geometry["intrinsics"][0],
        cam1_intrinsics=geometry["intrinsics"][1],
        T_cam1_cam0=geometry["T_cam1_cam0"].tolist(),
        T_cam0_cam1=geometry["T_cam0_cam1"].tolist(),
        T_imu_cam0=Ti0.tolist(),
    )
    rig = dict(
        T_cam0_rig=A.tolist(),
        T_cam1_rig=(A @ geometry["T_cam0_cam1"]).tolist(),
        T_imu_cam0=Ti0.tolist(),
    )
    basalt = copy.deepcopy(basalt_defaults)
    b = basalt["value0"]
    poses = []
    for T in (Ti0, Ti1):
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        poses.append(
            dict(zip(("px", "py", "pz", "qx", "qy", "qz", "qw"), map(float, [*T[:3, 3], *q])))
        )
    b["T_imu_cam"] = poses
    b["intrinsics"] = [dict(camera_type="kb4", intrinsics=dict(c)) for c in geometry["intrinsics"]]
    b["resolution"] = [list(geometry["resolution"]) for _ in range(2)]
    if imu_settings == "neutral":
        # These Basalt arrays contain bias and calibration corrections; neither
        # should be inherited from another device when using new geometry.
        for key in ("calib_accel_bias", "calib_gyro_bias"):
            b[key] = [0.0] * len(b[key])
        b["cam_time_offset_ns"] = 0
    elif imu_settings != "platform":
        raise ValueError("imu_settings must explicitly be neutral or platform")
    return {
        "stereo_kb4.json": stereo,
        "T_cam_rig.json": rig,
        "T_imu_cam.json": {"T_imu_cam0": Ti0.tolist(), "T_imu_cam1": Ti1.tolist()},
        "T_body_rig.json": {"T_body_rig": B.tolist()},
        "basalt_calib.json": basalt,
    }


def install_session_calibration(session, platform_dir, platform_basalt):
    """Select one calibration bundle and write it into the worker's local session."""
    session = Path(session)
    platform_dir = Path(platform_dir)
    platform_basalt = Path(platform_basalt)
    metadata_path = session / "meta_data.json"
    warnings = []
    if metadata_path.is_file():
        calibration = json.loads(metadata_path.read_text())
        for key in ("camera", "calibration"):
            calibration = calibration.get(key) if isinstance(calibration, dict) else None
        if isinstance(calibration, dict):
            if calibration.get("serial_match") is False:
                warnings.append("serial_match=false")
            if calibration.get("status") == "candidate":
                warnings.append("status=candidate")
    if warnings:
        print(f"[warning] UNVERIFIED_CALIBRATION: {', '.join(warnings)}", flush=True)
    geometry = read_flash_geometry(metadata_path)
    # Keep rig coordinates that existing consumers use. This is an output
    # convention. Both pose's stereo transform and VIO's cam0->body transform
    # are independent of the choice of rig frame.
    camera_to_rig = _transform(
        json.loads((platform_dir / "T_cam_rig.json").read_text())["T_cam0_rig"],
        "platform rig coordinate convention",
    )
    body_from_rig = geometry["T_imu_cam0"] @ np.linalg.inv(camera_to_rig)
    bundle = build_flash_bundle(
        geometry,
        json.loads(platform_basalt.read_text()),
        camera_to_rig=camera_to_rig,
        body_from_rig=body_from_rig,
        imu_settings="neutral",
    )
    for name, content in bundle.items():
        (session / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    return {
        "source": "recording_flash",
        "warnings": warnings,
        "field": FLASH_PATH,
        "metadata_sha256": file_sha256(metadata_path),
        "baseline_m": geometry["baseline_m"],
        "device": geometry["device"],
        "flash_provenance": geometry["provenance"],
        "rig_frame": "legacy_cam0_to_rig_convention",
        "body_frame": "recording_imu",
        "basalt_imu_settings": {
            "bias_calibration": "zero",
            "cam_time_offset_ns": 0,
            "noise_and_update_rate": "platform_defaults",
        },
    }
