"""Explicit pixel geometry adaptation; never infer crop offsets from shape."""

import json
import os
from pathlib import Path
import cv2
import numpy as np


def stereo_size(session):
    session = Path(session)
    images = [
        next(
            (
                p
                for p in (session / f"cam{i}").iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ),
            None,
        )
        for i in range(2)
    ]
    sizes = []
    for path in images:
        if path is None:
            raise ValueError("Missing camera image for calibration check")
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot decode calibration probe {path}")
        sizes.append([img.shape[1], img.shape[0]])
    if sizes[0] != sizes[1]:
        raise ValueError("Stereo image dimensions differ")
    return sizes[0]


def prepare_calibration(session, basalt_calib, *, require_exact_size=False):
    session = Path(session)
    path = session / "stereo_kb4.json"
    stereo = json.loads(path.read_text())
    old = stereo["resolution"]
    actual = stereo_size(session)
    basalt = json.loads(Path(basalt_calib).read_text())
    b = basalt["value0"]
    if b["resolution"] != [old, old]:
        raise ValueError("Basalt and pose source calibration resolutions differ")
    for i in range(2):
        if b["intrinsics"][i].get("camera_type", "kb4") != "kb4":
            raise ValueError("Expected KB4 Basalt calibration")
        for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"):
            if not np.isclose(
                stereo[f"cam{i}_intrinsics"][k],
                b["intrinsics"][i]["intrinsics"][k],
                atol=1e-6,
                rtol=1e-6,
            ):
                raise ValueError(
                    "Basalt and pose intrinsics differ; supply a consistent calibration bundle"
                )
    if old == actual:
        return Path(basalt_calib)
    if require_exact_size:
        raise ValueError(f"Decoded stereo size {actual} differs from recording calibration {old}")
    mapping = session / "image_geometry.json"
    if not mapping.exists():
        y0 = os.environ.get("PLATFORM_CROP_Y0", "").strip()
        if old == [1600, 1300] and actual == [1600, 1200] and y0:
            y0 = int(y0)
            if not 0 <= y0 <= 100:
                raise ValueError("PLATFORM_CROP_Y0 must be between 0 and 100")
            mapping.write_text(
                json.dumps(
                    dict(
                        source_resolution=old,
                        calibration_to_video=[[1, 0, 0], [0, 1, -y0], [0, 0, 1]],
                        source="explicit_PLATFORM_CROP_Y0",
                        crop_top_rows=y0,
                        crop_bottom_rows=100 - y0,
                    ),
                    indent=2,
                )
            )
        else:
            raise ValueError(
                f"Video is {actual}, calibration is {old}. Supply matching stereo/Basalt calibration or image_geometry.json with explicit calibration_to_video pixel transform; resizing/cropping cannot be guessed. For the known 1600x1300 -> 1600x1200 platform crop, set verified PLATFORM_CROP_Y0."
            )
    spec = json.loads(mapping.read_text())
    A = np.asarray(spec["calibration_to_video"], np.float64)
    if spec["source_resolution"] != old or A.shape != (3, 3) or not np.isfinite(A).all():
        raise ValueError("Invalid image_geometry source/transform")
    if (
        not np.allclose(A[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
        or A[0, 0] <= 0
        or A[1, 1] <= 0
    ):
        raise ValueError("Only explicit axis-aligned scale/crop pixel transforms are supported")
    for i in range(2):
        c = stereo[f"cam{i}_intrinsics"]
        bc = b["intrinsics"][i]["intrinsics"]
        for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"):
            if not np.isclose(c[k], bc[k], atol=1e-6, rtol=1e-6):
                raise ValueError(
                    "Basalt and pose intrinsics differ; supply a consistent calibration bundle"
                )
        for target in (c, bc):
            target["fx"] *= A[0, 0]
            target["fy"] *= A[1, 1]
            target["cx"] = A[0, 0] * target["cx"] + A[0, 2]
            target["cy"] = A[1, 1] * target["cy"] + A[1, 2]
    stereo["resolution"] = actual
    stereo["deployment_pixel_transform"] = spec
    b["resolution"] = [actual, actual]
    path.write_text(json.dumps(stereo, indent=2))
    dest = session / "basalt_calib_adapted.json"
    dest.write_text(json.dumps(basalt, indent=2))
    return dest
