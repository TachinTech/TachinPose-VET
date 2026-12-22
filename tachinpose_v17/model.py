"""Full EgoHand initialization with calibrated multimodal residual adaptation."""

import torch
from torch import nn

from .config import V17Config
from .fusion import GeometryCrossView
from .memory import CausalMemory
from .sensors import MultimodalFusion


class TachinPoseV17(nn.Module):
    def __init__(self, pose_model, config=None):
        super().__init__()
        self.config = V17Config() if config is None else config
        self.pose_model = pose_model
        c = self.config
        if c.feature_dim != 1280:
            raise ValueError("Production EgoHand checkpoint requires 1280 feature channels")
        self.cross_view = GeometryCrossView(
            c.feature_dim, c.fusion_dim, c.attention_heads, c.epipolar_sigma
        )
        self.sensors = MultimodalFusion(c)
        self.memory = CausalMemory(c)
        if c.freeze_backbone:
            self.pose_model.backbone.requires_grad_(False)
            self.pose_model.backbone.eval()

    @property
    def task(self):
        return self.pose_model.task

    @property
    def conditioning(self):
        return self.pose_model.conditioning

    @property
    def kp2d_head(self):
        return self.pose_model.kp2d_head

    @property
    def kp2d_translation(self):
        return self.pose_model.kp2d_translation

    @property
    def pose_release_id(self):
        return self.pose_model.pose_release_id

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_backbone:
            self.pose_model.backbone.eval()
        return self

    def _visual_inputs(self, batch):
        image = batch["images"]  # [B,V,3,256,256]; prepared canonical-left views
        if image.ndim != 5 or image.shape[2:] != (3, 256, 256):
            raise ValueError("images must be [B,V,3,256,256]")
        b, v = image.shape[:2]
        view_valid = batch["view_valid"].bool()
        if not view_valid[:, 0].all() or not torch.isfinite(image[:, 0]).all():
            raise ValueError("Reference view must be present and finite")
        # Never encode absent/NaN images. This also prevents BN/stat pollution.
        valid = view_valid & torch.isfinite(image).all(dim=(2, 3, 4))
        return image, valid

    def _encode_views(self, image, valid):
        b, v = image.shape[:2]
        encoded = self.pose_model.backbone(image[valid])
        if encoded.shape[1:] != (self.config.feature_dim, 16, 16):
            raise ValueError("DINOv3 must produce [N,1280,16,16] from RGB 256x256 crops")
        features = encoded.new_zeros(b, v, *encoded.shape[1:])
        features[valid] = encoded
        return features

    @torch.inference_mode()
    def encode_visual(self, batch):
        if self.training:
            raise RuntimeError("Visual feature caching is evaluation-only")
        image, valid = self._visual_inputs(batch)
        return self._encode_views(image, valid)

    def step(self, batch, state=None, *, predict_2d=True, vision_only=False):
        from gem.pose.conditioning import compute_crop_ray_angles, fourier_encode_angles

        if not vision_only and self.config.use_tactile and self.config.tactile_encoder == "lingbot":
            sensor = batch.get("sensors", {}).get("tactile")
            if sensor is None or sensor["values"].shape[-1] != self.config.feature_dim:
                raise ValueError("Expected tactile features from prepare_window()")
        image, valid = self._visual_inputs(batch)
        features = batch.get("visual_features")
        if features is not None:
            if features.shape != (len(image), image.shape[1], self.config.feature_dim, 16, 16):
                raise ValueError("Cached visual feature dimensions mismatch")
        else:
            features = self._encode_views(image, valid)
        fused = features[:, 0]
        transforms = batch.get("T_common_camera")
        if self.cross_view is not None:
            fused = self.cross_view(
                features,
                batch["K_views"],
                batch["bbox_views"],
                transforms,
                valid,
                batch.get("patch_valid"),
            )
        if not vision_only:
            fused = self.sensors(fused, batch.get("sensors", {}))
        # Time is relative float64 seconds, never absolute float32 epoch time.
        time = batch["time_seconds"]
        if not torch.isfinite(time).all():
            raise ValueError("Frame timestamps must be finite")
        context = self.memory(fused, time, state, batch.get("reset_memory"))
        ref = {**batch, "bbx_xys": batch["bbox_views"][:, 0], "K_fullimg": batch["K_views"][:, 0]}
        cliff = self.pose_model.conditioning(ref)
        angles = compute_crop_ray_angles(
            ref["bbx_xys"], ref["K_fullimg"], grid_hw=context.shape[-2:], crop_hw=(256, 256)
        )
        ray = fourier_encode_angles(angles, num_bands=self.pose_model.ray_pe_num_bands)
        if self.config.heads_fp32:
            with torch.autocast(device_type=context.device.type, enabled=False):
                output = self.pose_model.task(
                    context.float(), cliff_cond=cliff.float(), ray_feats=ray.float()
                )
                if predict_2d:
                    output.auxiliary["kp2d"] = self.pose_model.kp2d_head(features[:, 0].float())
        else:
            output = self.pose_model.task(context, cliff_cond=cliff, ray_feats=ray)
            # Direct image evidence stays independent of sensor/temporal priors.
            if predict_2d:
                output.auxiliary["kp2d"] = self.pose_model.kp2d_head(features[:, 0])
        new_state = self.memory.update(fused, output, time, state, batch.get("reset_memory"))
        return output, new_state

    def forward(self, batch):
        return self.step(batch)[0]

    def prepare_window(self, frames):
        if self.config.use_tactile and self.config.tactile_encoder == "lingbot":
            return self.sensors.tactile.prepare_window(frames)
        return frames
