# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by TachinTech for standalone hand inference.
"""Shared wrapper for a frozen SOMA runtime."""
from __future__ import annotations

import torch.nn as nn


class _NonPersistentFrozenRuntime(nn.Module):
    """Own a frozen runtime without contributing entries to parent checkpoints."""

    def __init__(self, runtime: nn.Module):
        super().__init__()
        runtime.requires_grad_(False)
        runtime.eval()
        # Deliberately bypass nn.Module.__setattr__: the runtime is fixed external
        # geometry and must not participate in recursive state_dict/load_state_dict.
        object.__setattr__(self, "_runtime", runtime)

    @property
    def module(self) -> nn.Module:
        return object.__getattribute__(self, "_runtime")

    def _apply(self, fn, recurse=True):
        # SOMA-X overrides ``_apply(fn)`` without PyTorch's newer ``recurse``
        # keyword, so call the portable one-argument module hook.
        self.module._apply(fn)
        return super()._apply(fn, recurse=recurse)

    def train(self, mode: bool = True) -> _NonPersistentFrozenRuntime:
        # The body runtime is deterministic geometry, not a learned submodule.
        super().train(False)
        self.module.eval()
        return self

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        if destination is None:
            destination = {}
        return destination

    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:
        return
