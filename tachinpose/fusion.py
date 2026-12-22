"""Geometry-biased cross-view attention."""

import torch
from torch import nn
import torch.nn.functional as F

from .frames import epipolar_bias, patch_rays


class SafeCrossAttention(nn.Module):
    def __init__(self, channels, hidden=256, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, hidden)
        self.kv = nn.Linear(channels, 2 * hidden)
        self.out = nn.Linear(hidden, channels)
        # Only the output is zero: it learns immediately, Q/K/V follow next step.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query, context, valid, bias=None):
        finite = torch.isfinite(context).all(-1)
        valid = valid.bool() & finite
        context = torch.where(valid[..., None], context, torch.zeros_like(context))
        active = valid.any(-1)
        # A finite dummy key avoids all-masked softmax, then kills the residual.
        valid = valid.clone()
        valid[:, 0] |= ~active
        q = self.q(self.norm(query))
        k, v = self.kv(self.norm(context)).chunk(2, -1)

        def split(x):
            return x.reshape(len(x), -1, self.heads, x.shape[-1] // self.heads).transpose(1, 2)

        mask = q.new_zeros(len(q), 1, q.shape[1], k.shape[1])
        if bias is not None:
            mask = mask + bias[:, None].to(mask)
        mask = mask.masked_fill(~valid[:, None, None, :], float("-inf"))
        attended = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
        attended = attended.transpose(1, 2).reshape_as(q)
        residual = self.out(attended)
        return query + torch.where(active[:, None, None], residual, torch.zeros_like(residual))


class GeometryCrossView(nn.Module):
    def __init__(self, channels=1280, hidden=256, heads=8, sigma=0.025):
        super().__init__()
        self.sigma = sigma
        self.attention = SafeCrossAttention(channels, hidden, heads)

    def forward(self, features, K, boxes, transforms, view_valid, patch_valid=None):
        b, v, c, h, w = features.shape
        if v < 2:
            return features[:, 0]
        # Missing views may carry NaNs in pixels, but camera metadata is required finite.
        if not (
            torch.isfinite(K).all()
            and torch.isfinite(boxes).all()
            and torch.isfinite(transforms).all()
        ):
            raise ValueError("Calibration must be finite, including for missing views")
        tokens = features.flatten(-2).transpose(-1, -2)
        rays = patch_rays(K, boxes, (h, w))
        bias = epipolar_bias(rays, transforms, self.sigma)
        bias = bias.permute(0, 2, 1, 3).reshape(b, h * w, (v - 1) * h * w)
        valid = view_valid[:, 1:, None].expand(b, v - 1, h * w)
        if patch_valid is not None:
            valid = valid & patch_valid[:, 1:].reshape(b, v - 1, h * w).bool()
        context = tokens[:, 1:].reshape(b, -1, c)
        result = self.attention(tokens[:, 0], context, valid.reshape(b, -1), bias)
        return result.transpose(1, 2).reshape(b, c, h, w)
