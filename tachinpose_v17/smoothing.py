"""Offline physical SOMA parameter smoothing with consistent FK and projections.

Reuses GEM-X's motion-adaptive filtering math, but keeps the original camera
PTS and V17 output contract. Raw files are never modified. No calibration,
learned model weights, or independent mesh vertices are filtered.
"""

from dataclasses import asdict

import cv2
import numpy as np
import torch

from gem.pose.smoothing import (
    AdaptiveSmoothingConfig,
    smooth_rotations,
    smooth_shape,
    smooth_translation,
)
from .export import anatomical_wrist
from .frames import transform_points
from .landmarks import Landmark21

PARAMETERS = ("wrist_orient", "hand_pose", "identity_coeffs", "scale_params")


def contiguous_segments(records, config, frame_ordinals=None):
    """Split missing rows, invalid parameters and real gaps; never compress time."""
    if not records:
        return []
    stamps = [int(r["timestamp_ns"][0]) for r in records]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Prediction camera timestamps must be strictly increasing")
    if frame_ordinals is not None and len(frame_ordinals) != len(records):
        raise ValueError("One frame ordinal is required per prediction")
    sides = [bool(r["right_hand"][0]) for r in records]
    if len(set(sides)) != 1:
        raise ValueError("Smooth one physical hand track at a time")
    segments, current = [], []
    for i, r in enumerate(records):
        if r.get("variant") == "smoothed":
            raise ValueError("Smooth raw predictions, not an already smoothed variant")
        if r.get("parameter_convention") != "physical_side_camera" or r.get("units") != "meters":
            raise ValueError("Smoothing requires exported physical-side parameters")
        if r["camera_translation"].shape != (1, 3):
            raise ValueError("One frame/hand is required per prediction record")
        valid = all(torch.isfinite(r["soma_parameters"][k]).all().item() for k in PARAMETERS)
        if valid:
            rotations = torch.cat(
                [r["soma_parameters"][k].float() for k in ("wrist_orient", "hand_pose")], 1
            )
            valid &= bool((torch.linalg.det(rotations) > 1e-6).all())
        valid &= bool(torch.isfinite(r["camera_translation"]).all())
        valid &= bool(r["camera_translation"][0, 2] > 1e-4)
        gap = bool(current) and (stamps[i] - stamps[current[-1]]) * 1e-9 > config.max_gap_seconds
        if current and frame_ordinals is not None:
            gap |= frame_ordinals[i] != frame_ordinals[current[-1]] + 1
        if not valid or gap:
            if current:
                segments.append(current)
            current = []
        if valid:
            current.append(i)
    if current:
        segments.append(current)
    return segments


def rebuild_record(
    record, parameters, translation, decoded, *, source_camera=None, include_mesh=True
):
    """Recompute every geometry-dependent V17 field in physical camera axes."""
    result = dict(record)
    joints = decoded["joints"].detach().cpu().float() + translation[:, None]
    points = Landmark21()(joints)
    wrist = anatomical_wrist(points)
    result.update(
        soma_parameters=parameters,
        camera_translation=translation,
        joints25_camera=joints,
        joints21_camera=points,
        T_camera_wrist=wrist,
        joints_cam0=points,
        T_cam0_wrist=wrist,
        variant="smoothed",
    )
    if include_mesh:
        result["vertices_camera"] = (
            decoded["vertices"].detach().cpu().float() + translation[:, None]
        )
        result["faces"] = decoded["faces"].detach().cpu()
    for frame in ("rig", "world"):
        key = f"T_{frame}_camera"
        if key in record:
            T = record[key].cpu().float()
            result.update(
                {
                    f"joints21_{frame}": transform_points(points, T),
                    f"joints25_{frame}": transform_points(joints, T),
                    f"joints_{frame}": transform_points(points, T),
                    f"T_{frame}_wrist": T @ wrist,
                }
            )
    if record.get("pinhole_K") is not None and "R_source_crop" in record:
        crop = joints @ record["R_source_crop"].cpu().float()
        uvh = crop @ record["pinhole_K"].cpu().float().transpose(-1, -2)
        valid = torch.isfinite(uvh).all(-1) & (crop[..., 2] > 1e-4)
        pixels = uvh[..., :2] / torch.where(valid, uvh[..., 2], 1)[..., None]
        pixels = pixels.masked_fill(~valid[..., None], float("nan"))
        result.update(
            raw_keypoints25_pixels=record["keypoints25_pixels"],
            keypoints25_pixels=pixels,
            keypoints25_pinhole_pixels=pixels,
            projection_valid=valid,
            keypoints25_origin="smoothed_geometry_projection",
        )
    if source_camera is not None:
        K, D, size = source_camera
        pixels, _ = cv2.fisheye.projectPoints(
            joints[0].double().numpy().reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D
        )
        pixels = torch.tensor(pixels.reshape(1, -1, 2), dtype=torch.float32)
        valid = torch.isfinite(pixels).all(-1) & (joints[..., 2] > 1e-4)
        valid &= ((pixels >= 0) & (pixels < pixels.new_tensor(size))).all(-1)
        result.update(keypoints25_source_pixels=pixels, source_projection_valid=valid)
    elif "keypoints25_source_pixels" in record:
        raise ValueError("Source camera is required to refresh saved source projections")
    return result


@torch.inference_mode()
def smooth_records(
    records,
    geometry,
    *,
    config=None,
    frame_ordinals=None,
    source_camera=None,
    batch_size=64,
    include_mesh=True,
):
    config = config or AdaptiveSmoothingConfig()
    if batch_size < 1:
        raise ValueError("FK batch size must be positive")
    segments = contiguous_segments(records, config, frame_ordinals)
    output = [dict(r, smoothing={"status": "invalid_preserved_raw"}) for r in records]
    device = geometry._device_anchor.device
    for indices in segments:
        rows = [records[i] for i in indices]
        origin = int(rows[0]["timestamp_ns"][0])
        times = np.array([(int(r["timestamp_ns"][0]) - origin) * 1e-9 for r in rows])
        parameters = {
            k: torch.cat([r["soma_parameters"][k].cpu() for r in rows]).float().numpy()
            for k in PARAMETERS
        }
        rotations = np.concatenate((parameters["wrist_orient"], parameters["hand_pose"]), axis=1)
        rotations = smooth_rotations(rotations, times, config)
        parameters["wrist_orient"], parameters["hand_pose"] = rotations[:, :1], rotations[:, 1:]
        for k in ("identity_coeffs", "scale_params"):
            parameters[k] = smooth_shape(parameters[k], times, config.shape_sigma_seconds)
        translation = smooth_translation(
            torch.cat([r["camera_translation"].cpu() for r in rows]).numpy(), times, config
        )
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            physical = {
                k: torch.tensor(v[start:stop], dtype=torch.float32, device=device)
                for k, v in parameters.items()
            }
            decoded = geometry.forward_physical(
                physical,
                right=torch.full(
                    (stop - start,), bool(rows[0]["right_hand"][0]), device=device, dtype=torch.bool
                ),
            )
            for j in range(start, stop):
                result = rebuild_record(
                    rows[j],
                    {
                        k: torch.tensor(v[j : j + 1], dtype=torch.float32)
                        for k, v in parameters.items()
                    },
                    torch.tensor(translation[j : j + 1], dtype=torch.float32),
                    {
                        k: decoded[k][j - start : j - start + 1]
                        for k in ("joints", "vertices", "faces")
                    },
                    source_camera=source_camera,
                    include_mesh=include_mesh,
                )
                result["smoothing"] = {
                    "status": "filtered",
                    "method": "gem_adaptive_soma",
                    "config": asdict(config),
                    "time_basis": "original_camera_pts_seconds",
                    "offline_bidirectional": True,
                    "segment_frames": len(rows),
                    "segment_first_frame": rows[0]["frame_ids"][0],
                }
                output[indices[j]] = result
    return output, {
        "input_frames": len(records),
        "segments": len(segments),
        "valid_frames": sum(map(len, segments)),
        "config": asdict(config),
        "method": "gem_adaptive_soma",
        "offline_bidirectional": True,
    }
