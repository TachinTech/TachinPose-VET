# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by TachinTech for standalone hand inference.

from .base import PoseTask
from .hand import HandTask

__all__ = ["PoseTask", "HandTask"]
