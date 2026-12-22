"""Explicit anatomical observation mapping, versioned separately from SOMA FK."""

import json
from pathlib import Path

import torch
from torch import nn


class Landmark21(nn.Module):
    """Wrist, thumb4, then MCP/PIP/DIP/tip for the other four fingers.

    SOMA adds one metacarpal joint per long finger. This initial semantic map
    follows the official converter; it is not an empirically calibrated surface
    regressor. Pilot residuals must establish its adequacy on raw observations.
    """

    version = "soma033-anatomical21-v1"
    indices = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)

    def __init__(self, specification=None):
        super().__init__()
        spec = {} if specification is None else json.loads(Path(specification).read_text())
        matrix = torch.zeros(21, 25)
        matrix[torch.arange(21), torch.tensor(self.indices)] = 1
        if "regressor" in spec:
            matrix = torch.as_tensor(spec["regressor"], dtype=torch.float32)
        if matrix.shape != (21, 25) or not torch.isfinite(matrix).all():
            raise ValueError("Landmark regressor requires finite [21,25] weights")
        if not torch.allclose(matrix.sum(-1), torch.ones(21), atol=1e-5):
            raise ValueError("Landmark rows must sum to one to preserve translation")
        self.register_buffer("regressor", matrix)

    def forward(self, joints):
        if joints.shape[-2:] != (25, 3):
            raise ValueError("Expected SOMA joints [...,25,3]")
        return torch.einsum("ij,...jk->...ik", self.regressor.to(joints), joints)
