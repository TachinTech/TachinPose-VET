"""Independent sensor branches with explicit anatomical slot identities."""

import torch
from torch import nn

from .fusion import SafeCrossAttention


class SensorBranch(nn.Module):
    def __init__(self, inputs, slots, channels=1280, hidden=256, heads=8):
        super().__init__()
        self.slots = slots
        self.encode = nn.Sequential(nn.Linear(inputs, channels), nn.GELU(), nn.LayerNorm(channels))
        self.identity = nn.Embedding(slots, channels)
        self.fuse = SafeCrossAttention(channels, hidden, heads)

    def forward(self, visual, values, valid, slot_ids=None):
        if values.shape[:-1] != valid.shape:
            raise ValueError("Sensor mask must match observations")
        valid = valid.bool() & torch.isfinite(values).all(-1)
        values = torch.where(valid[..., None], values, 0)
        if slot_ids is None:
            if values.shape[1] != self.slots:
                raise ValueError("Explicit slot_ids required for variable-count observations")
            slot_ids = torch.arange(self.slots, device=values.device).expand(len(values), -1)
        if (((slot_ids < 0) | (slot_ids >= self.slots)) & valid).any():
            raise ValueError("Sensor slot identity out of bounds")
        slot_ids = torch.where(valid, slot_ids, 0)
        tokens = self.encode(values) + self.identity(slot_ids)
        return self.fuse(visual, tokens, valid)


class MultimodalFusion(nn.Module):
    """Fuse fingertip poses, 21 skeleton joints, tactile tokens and IMU samples."""

    def __init__(self, config):
        super().__init__()
        args = (config.feature_dim, config.fusion_dim, config.attention_heads)
        from .tactile.encoder import LingBotTactile

        self.emf = SensorBranch(9, 5, *args)
        self.qn = SensorBranch(3, 21, *args)
        self.tactile = LingBotTactile(config)
        self.imu = SensorBranch(7, 1, *args)

    def forward(self, features, sensors):
        b, c, h, w = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        for name in ("emf", "qn", "tactile", "imu"):
            branch = getattr(self, name)
            if branch is None or name not in sensors:
                continue
            row = sensors[name]
            slots = row.get("slot_ids")
            if name == "imu":
                slots = torch.zeros(row["valid"].shape, device=tokens.device, dtype=torch.long)
                if bool((row["values"][..., -1][row["valid"].bool()] > 0).any()):
                    raise ValueError("IMU window contains future samples")
            tokens = branch(tokens, row["values"], row["valid"], slots)
        return tokens.transpose(1, 2).reshape(b, c, h, w)
