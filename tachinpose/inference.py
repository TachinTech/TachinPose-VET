"""Causal native-checkpoint inference with explicit per-track memory lifetime."""

import torch

from .config import V17Config
from .model import TachinPoseV17


def inference_inputs(batch):
    """Only observable camera/sensor inputs may reach prediction APIs."""
    allowed = {
        "images",
        "view_valid",
        "patch_valid",
        "K_views",
        "bbox_views",
        "T_common_camera",
        "time_seconds",
        "reset_memory",
        "sensors",
        "right_hand",
        "img_size",
        "source_img_size",
        "pinhole_pixel_offset",
        "original_K_fullimg",
        "original_bbx_xys",
        "R_source_crop",
        "R_source_crop_views",
        "visual_features",
        "session",
        "side",
        "stem",
    }
    return {name: value for name, value in batch.items() if name in allowed}


def load_model(directory, *, device="cpu"):
    """Combine verified release tensors with the pinned frozen encoder."""
    import json
    from safetensors.torch import load_file
    from gem.pose.api import build_pose_model, hand_config
    from .tactile.encoder import project_path
    from .provenance import file_sha256

    saved = json.loads((directory / "config.json").read_text())
    if saved["schema"] != "tachinpose-vet-1.5.1":
        raise ValueError("Unsupported model configuration")
    config = V17Config(**saved["config"])
    if saved["layout_sha256"] != file_sha256(project_path(config.lingbot_layout)):
        raise ValueError("Tactile layout checksum mismatch")
    architecture = hand_config()
    architecture.backbone["drop_path_rate"] = 0.1
    with torch.device("meta"):
        model = TachinPoseV17(build_pose_model(architecture), config)
    state = load_file(directory / "model.safetensors")
    encoder = torch.load(
        directory / "lingbot/encoder.pt", map_location="cpu", mmap=True, weights_only=True
    )
    state.update({"sensors.tactile.encoder." + k: v for k, v in encoder.items()})
    model.load_state_dict(state, strict=True, assign=True)
    model.asset_manifest_sha256 = saved["asset_manifest_sha256"]
    return model.to(device).eval()


class HandReconstructor:
    """Pair the released model with the matching SOMA-Hand geometry."""

    def __init__(self, model, assets):
        from pathlib import Path
        from .provenance import file_sha256
        from gem.pose.api import hand_config
        from gem.pose.geometry.hand import HandGeometry
        from gem.pose.predictor import PoseInferenceConfig, PosePredictor

        self.model = model.eval()
        expected = getattr(model, "asset_manifest_sha256", None)
        if expected is not None and expected != file_sha256(Path(assets) / "asset_manifest.json"):
            raise ValueError("Inference SOMA asset manifest differs from training")
        self.predictor = PosePredictor(
            model,
            HandGeometry(assets, mode="torch"),
            PoseInferenceConfig(**hand_config().inference),
        )
        self.predictor.to(next(model.parameters()).device).eval()
