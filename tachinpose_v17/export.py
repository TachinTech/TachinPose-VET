"""Native physical-side SOMA outputs and explicit 21-landmark compatibility."""

from pathlib import Path

import torch
import torch.nn.functional as F

from .frames import transform_points
from .landmarks import Landmark21


def anatomical_wrist(joints21):
    z = F.normalize(joints21[:, 9] - joints21[:, 0], dim=-1)
    thumb = joints21[:, 1] - joints21[:, 0]
    x = F.normalize(thumb - (thumb * z).sum(-1, keepdim=True) * z, dim=-1)
    y = torch.linalg.cross(z, x)
    T = (
        torch.eye(4, device=joints21.device, dtype=joints21.dtype)
        .expand(len(joints21), 4, 4)
        .clone()
    )
    T[:, :3, :3] = torch.stack((x, y, z), -1)
    T[:, :3, 3] = joints21[:, 0]
    return T


def prediction_arrays(
    prediction,
    *,
    T_rig_camera=None,
    T_world_camera=None,
    projector=None,
    timestamps_ns=None,
    frame_ids=None,
    source_camera=None,
    pinhole_camera=None,
    tracking=None,
):
    """Geometry already includes translation. Never add camera_translation again."""
    projector = (projector or Landmark21()).to(prediction.joints_camera.device)
    joints25 = prediction.joints_camera
    points = projector(joints25)
    wrist = anatomical_wrist(points)
    result = {
        "schema": "tachin-soma-prediction-v1",
        "soma_version": "0.3.3",
        "units": "meters",
        "parameter_convention": "physical_side_camera",
        "joint_coordinates": "absolute_camera",
        "landmark_mapping": projector.version,
        "wrist_axes": "+X thumb in palm; +Z wrist to middle MCP; +Y Z cross X",
        "soma_parameters": prediction.parameters,
        "right_hand": prediction.right_hand,
        "camera_translation": prediction.camera_translation,
        "joints25_camera": joints25,
        "vertices_camera": prediction.vertices_camera,
        "faces": prediction.faces,
        "joints21_camera": points,
        "T_camera_wrist": wrist,
        "joints_cam0": points,
        "T_cam0_wrist": wrist,
        "keypoints25_pixels": prediction.keypoints_2d,
        "projection_valid": prediction.projection_valid,
    }
    result["keypoints25_pinhole_pixels"] = prediction.keypoints_2d
    result["keypoints25_pixel_frame"] = "hand_centered_pinhole"
    result["keypoints25_pixel_hand_convention"] = "physical_unmirrored"
    result["pinhole_K"] = getattr(prediction, "intrinsics", None)
    if pinhole_camera is not None:
        result["pinhole_K"], result["R_source_crop"] = pinhole_camera
    if source_camera is not None:
        import cv2
        import numpy as np

        K, D, size = source_camera
        projected = []
        for camera_points in joints25.detach().cpu().double().numpy():
            pixels, _ = cv2.fisheye.projectPoints(
                camera_points.reshape(-1, 1, 3),
                np.zeros(3),
                np.zeros(3),
                np.asarray(K, dtype=np.float64),
                np.asarray(D, dtype=np.float64),
            )
            projected.append(pixels.reshape(-1, 2))
        pixels = torch.tensor(np.stack(projected), device=joints25.device, dtype=torch.float32)
        valid = torch.isfinite(pixels).all(-1) & (joints25[..., 2] > 0)
        valid &= ((pixels >= 0) & (pixels < pixels.new_tensor(size))).all(-1)
        result.update(
            keypoints25_source_pixels=pixels,
            source_projection_valid=valid,
            source_K=torch.as_tensor(K),
            source_distortion=torch.as_tensor(D),
            source_camera_model="KB4",
        )
    for frame, T in (("rig", T_rig_camera), ("world", T_world_camera)):
        if T is not None:
            result[f"T_{frame}_camera"] = T
            result[f"joints21_{frame}"] = transform_points(points, T)
            result[f"joints25_{frame}"] = transform_points(joints25, T)
            result[f"T_{frame}_wrist"] = T @ wrist
            result[f"joints_{frame}"] = result[f"joints21_{frame}"]
    if timestamps_ns is not None:
        stamps = torch.as_tensor(timestamps_ns, dtype=torch.int64)
        if stamps.shape != (len(joints25),):
            raise ValueError("timestamps_ns must contain one int64 camera PTS per prediction")
        result["timestamp_ns"] = stamps
        result["timestamp_clock"] = "camera_pts"
    if frame_ids is not None:
        if len(frame_ids) != len(joints25):
            raise ValueError("frame_ids must match prediction batch")
        result["frame_ids"] = list(frame_ids)
    if tracking is not None:
        result["tracking"] = dict(tracking)
    return result


def save_prediction(path, prediction, **kwargs):
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu(prediction_arrays(prediction, **kwargs)), path)
