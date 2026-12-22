"""Coordinate operations; T_target_source maps source points to target axes."""

import torch
from torch import Tensor


def transform_points(points: Tensor, transform: Tensor) -> Tensor:
    return points @ transform[..., :3, :3].transpose(-1, -2) + transform[..., None, :3, 3]


def mirror_vectors(value: Tensor, *, axial: bool = False) -> Tensor:
    """Reflection through camera X; angular velocity is an axial vector."""
    signs = value.new_tensor([1, -1, -1] if axial else [-1, 1, 1])
    return value * signs


def mirror_camera(K: Tensor, bbox: Tensor, width: Tensor):
    reflection = torch.diag(K.new_tensor([-1, 1, 1]))
    pixel = torch.eye(3, device=K.device, dtype=K.dtype).expand_as(K).clone()
    pixel[..., 0, 0] = -1
    pixel[..., 0, 2] = width - 1
    result = bbox.clone()
    result[..., 0] = width - 1 - bbox[..., 0]
    return pixel @ K @ reflection, result


def patch_rays(K: Tensor, bbox: Tensor, grid_hw: tuple[int, int]) -> Tensor:
    """Patch centers in the same full-image frame as CLIFF and RayPE."""
    h, w = grid_hw
    y, x = torch.meshgrid(
        (torch.arange(h, device=K.device, dtype=torch.float32) + 0.5) / h - 0.5,
        (torch.arange(w, device=K.device, dtype=torch.float32) + 0.5) / w - 0.5,
        indexing="ij",
    )
    grid = torch.stack((x, y), -1).reshape(-1, 2)
    xy = bbox[..., None, :2].float() + bbox[..., None, 2:].float() * grid
    pixels = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    rays = torch.linalg.solve(K.float(), pixels.transpose(-1, -2)).transpose(-1, -2)
    return torch.nn.functional.normalize(rays, dim=-1)


def epipolar_bias(rays: Tensor, transforms: Tensor, sigma: float) -> Tensor:
    """Angular distance from cam0's epipolar planes; supports reflected axes.

    rays[B,V,N,3], transforms[B,V,4,4] map prepared camera -> common camera.
    Pure rotation uses angular ray matching instead of a degenerate epipole.
    """
    with torch.autocast(device_type=rays.device.type, enabled=False):
        return _epipolar_bias_fp32(rays.float(), transforms.float(), sigma)


def _epipolar_bias_fp32(rays, transforms, sigma):
    world = rays @ transforms[..., :3, :3].transpose(-1, -2)
    centers = transforms[..., :3, 3].float()
    reference = world[:, 0]
    offsets = centers[:, 1:] - centers[:, :1]
    normal = torch.linalg.cross(offsets[:, :, None, :], reference[:, None], dim=-1)
    norm = normal.norm(dim=-1, keepdim=True)
    plane = normal / norm.clamp_min(1e-8)
    distance = torch.einsum("bvqc,bvkc->bvqk", plane, world[:, 1:]).abs()
    ray_distance = (reference[:, None, :, None, :] - world[:, 1:, None, :, :]).norm(dim=-1)
    # A ray collinear with the baseline has an uninformative epipolar plane.
    pure_rotation = offsets.norm(dim=-1) < 1e-6
    distance = torch.where(pure_rotation[..., None, None], ray_distance, distance)
    return (-0.5 * (distance / sigma).square()).clamp_min(-80)
