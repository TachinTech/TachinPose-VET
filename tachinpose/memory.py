from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .fusion import SafeCrossAttention


@dataclass
class MemoryState:
    features: Tensor  # [B,L,C], previous frames only
    pose: Tensor  # [B,L,12], wrist matrix + raw depth/lateral camera
    time: Tensor  # [B,L], seconds
    valid: Tensor  # [B,L]

    def detach(self):
        return MemoryState(*(x.detach() for x in (self.features, self.pose, self.time, self.valid)))


class CausalMemory(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.capacity = config.memory_frames
        self.max_gap = config.max_gap_seconds
        self.condition = nn.Sequential(
            nn.Linear(13, config.feature_dim),
            nn.GELU(),
            nn.Linear(config.feature_dim, config.feature_dim),
        )
        self.attention = SafeCrossAttention(
            config.feature_dim, config.fusion_dim, config.attention_heads
        )

    def forward(self, features, time, state=None, reset=None):
        if state is None or self.capacity == 0 or state.features.shape[1] == 0:
            return features
        dt = time[:, None] - state.time
        valid = state.valid & (dt > 0) & (dt <= self.max_gap * self.capacity)
        # A gap or reordered frame invalidates the whole history for that row.
        newest = state.time[:, -1]
        discontinuity = (time <= newest) | (time - newest > self.max_gap)
        if reset is not None:
            discontinuity |= reset.bool()
        valid = valid & ~discontinuity[:, None]
        cond = torch.cat((state.pose, dt[..., None]), -1)
        valid &= torch.isfinite(cond).all(-1) & torch.isfinite(state.features).all(-1)
        cond = torch.where(valid[..., None], cond, 0)
        context = torch.where(valid[..., None], state.features, 0) + self.condition(
            cond.to(features.dtype)
        )
        b, c, h, w = features.shape
        result = self.attention(features.flatten(2).transpose(1, 2), context, valid)
        return result.transpose(1, 2).reshape(b, c, h, w)

    def update(self, features, head, time, state=None, reset=None):
        pose = torch.cat((head.parameters["wrist_orient"].flatten(1), head.pred_cam), -1)
        current = features.mean((-1, -2))[:, None]
        pose = pose[:, None]
        time = time[:, None]
        valid = torch.ones_like(time, dtype=torch.bool)
        if state is not None and state.features.shape[1]:
            keep = state.valid.clone()
            discontinuity = (time[:, 0] <= state.time[:, -1]) | (
                time[:, 0] - state.time[:, -1] > self.max_gap
            )
            if reset is not None:
                discontinuity |= reset.bool()
            keep &= ~discontinuity[:, None]
            current = torch.cat((state.features, current), 1)
            pose = torch.cat((state.pose, pose), 1)
            time = torch.cat((state.time, time), 1)
            valid = torch.cat((keep, valid), 1)
        n = self.capacity
        return MemoryState(
            current[:, -n:] if n else current[:, :0],
            pose[:, -n:] if n else pose[:, :0],
            time[:, -n:] if n else time[:, :0],
            valid[:, -n:] if n else valid[:, :0],
        )
