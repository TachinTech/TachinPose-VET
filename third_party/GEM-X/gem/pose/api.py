# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by TachinTech for standalone hand inference.

"""Hand architecture and crop conventions for the released weights."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gem.common.backbones import DinoV3Backbone
from .conditioning import CliffConditioning
from .heads import SOMAHandHeadV2
from .model import PoseModel
from .tasks import HandTask


@dataclass
class PoseReleaseConfig:
    """Architecture and crop semantics supplied by a public release config."""

    task: str
    head: dict[str, Any]
    backbone: dict[str, Any] = field(default_factory=dict)
    conditioning: dict[str, Any] | None = None
    backbone_input_crop_w: tuple[int, int] | None = None
    ray_pe_num_bands: int | None = None
    kp2d_translation: dict[str, Any] | None = None
    pose_release_id: str | None = None
    inference: dict[str, Any] = field(default_factory=dict)


def hand_config() -> PoseReleaseConfig:
    """Final EgoHand GA s060000: RayPE, log-lambda depth and separate 2D joints."""
    return PoseReleaseConfig(
        task="hand",
        backbone={"name": "dinov3_vith16plus", "drop_path_rate": 0.0},
        head={
            "num_finger_joints": 24,
            "num_identity_coeffs": 5,
            "num_scale_params": 27,
            "transformer_dim": 1024,
            "transformer_depth": 6,
            "transformer_heads": 8,
            "transformer_dim_head": 64,
            "transformer_mlp_dim": 1024,
            "transformer_context_dim": 1280,
            "transformer_dropout": 0.0,
            "transformer_emb_dropout": 0.0,
            "ief_iters": 1,
            "learnable_init": True,
            "use_init_to_token": True,
            "two_layer_heads": True,
            "per_layer_predictions": True,
            "cliff_cond_dim": 3,
            "ray_cond_dim": 32,
            "camera_scale_mode": "ste_clamp",
            "camera_depth_mode": "log_lambda",
            "init_global_scale": 1.0,
            "init_camera_scalar": -1.8199350824986398,
            "camera_scalar_std": 0.3735116511306386,
        },
        conditioning={"camera_mode": "sam3db_perspective"},
        ray_pe_num_bands=8,
        kp2d_translation={
            "enabled": True,
            "topology": "separate",
            "num_joints": 25,
            "d_model": 256,
            "feat_hw": [16, 16],
            "decoder_depth": 3,
            "num_heads": 8,
            "presence_threshold": 0.5,
            "negative_presence_weight": 1.0,
            "min_points": 4,
            "min_depth": 1.0e-4,
            "damping": 1.0e-6,
            "max_condition_number": 1.0e6,
        },
        pose_release_id="gem-pose-hand-ga-s060000",
        inference={
            "hand_mirror": "full_image",
            "camera_representation": "log_lambda",
            "camera_log_value_bounds": [-3.5, 3.0],
        },
    )


def build_pose_model(release: PoseReleaseConfig | Mapping[str, Any]) -> PoseModel:
    """Construct a parameter model without loading or downloading weights."""
    if not isinstance(release, PoseReleaseConfig):
        release = PoseReleaseConfig(**release)
    if release.task != "hand":
        raise ValueError(f"Unsupported pose task {release.task!r}")
    options = dict(release.backbone)
    if isinstance(options.get("config"), Mapping):
        from transformers import DINOv3ViTConfig

        options["config"] = DINOv3ViTConfig(**options["config"])
    backbone = DinoV3Backbone(**options)
    task = HandTask(SOMAHandHeadV2(**release.head))
    kp2d_head = None
    keypoints = release.kp2d_translation or {}
    if keypoints.get("enabled", False):
        from .heads.rletr_occ_head import RLETransformerOccHead

        if release.task != "hand" or keypoints.get("topology") != "separate":
            raise ValueError("Direct keypoint translation requires a separate Hand decoder")
        kp2d_head = RLETransformerOccHead(
            in_channels=release.head["transformer_context_dim"],
            num_joints=keypoints["num_joints"],
            d_model=keypoints["d_model"],
            depth=keypoints["decoder_depth"],
            n_heads=keypoints["num_heads"],
            feat_hw=tuple(keypoints["feat_hw"]),
        )
    return PoseModel(
        backbone,
        task,
        conditioning=(
            None if release.conditioning is None else CliffConditioning(**release.conditioning)
        ),
        backbone_input_crop_w=release.backbone_input_crop_w,
        ray_pe_num_bands=release.ray_pe_num_bands,
        kp2d_head=kp2d_head,
        kp2d_translation=release.kp2d_translation,
        pose_release_id=release.pose_release_id,
    )
