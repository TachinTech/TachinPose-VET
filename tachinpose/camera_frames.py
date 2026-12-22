"""Hand-centered crop cameras and explicit physical-source reconstruction."""

from dataclasses import replace
from functools import lru_cache

import torch


def canonical_rotation(rotation, right):
    """Physical crop->source rotation in canonical-left camera axes."""
    reflection = (
        torch.eye(3, dtype=rotation.dtype, device=rotation.device).expand_as(rotation).clone()
    )
    reflection[..., 0, 0] = torch.where(right, -1.0, 1.0).to(rotation)
    return reflection @ rotation @ reflection


def source_points_to_model(points, rotation_source_crop, right):
    result = points @ rotation_source_crop
    result = result.clone()
    result[..., 0] *= torch.where(right, -1.0, 1.0).to(result)[..., None]
    return result


@lru_cache(maxsize=4)
def canonical_wrist_basis(assets):
    from gem.pose.geometry.hand import HandGeometry

    geometry = HandGeometry(assets, mode="torch")
    layer = geometry._layer("left", torch.device("cpu"))
    return torch.linalg.solve(layer.bind_pose_world[0].double(), layer.t_pose_world[0].double())[
        :3, :3
    ].clone()


def rotate_canonical_wrist(wrist, rotation, basis):
    """SOMA root rotations require the rig basis, not direct left multiplication."""
    basis = basis.to(device=wrist.device, dtype=torch.float64)
    return (basis @ rotation.double() @ basis.T @ wrist.double()).to(wrist.dtype)


def restore_source_prediction(prediction, rotation_source_crop, geometry):
    rotation = rotation_source_crop.to(prediction.joints_camera).float()
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        wrist = geometry.rotate_wrist_orientation(
            prediction.parameters["wrist_orient"], rotation, right=prediction.right_hand
        )
        return replace(
            prediction,
            parameters={**prediction.parameters, "wrist_orient": wrist},
            joints_camera=prediction.joints_camera @ rotation.transpose(-1, -2),
            vertices_camera=prediction.vertices_camera @ rotation.transpose(-1, -2),
            camera_translation=(rotation @ prediction.camera_translation[..., None]).squeeze(-1),
            # The retained 2D predictions live in the virtual pinhole view.
            # A source fisheye camera has no single pinhole K for these 3D points.
            intrinsics=None,
        )
