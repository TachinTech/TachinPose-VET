"""Lossless native RGB256 crops with camera metadata; never resize on read."""

import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch


FIELDS = (
    "bbox",
    "K",
    "original_bbox",
    "original_K",
    "image_size",
    "source_image_size",
    "pinhole_pixel_offset",
    "patch_valid",
    "R_source_crop",
)


def normalize_rgb(rgb):
    pixels = rgb.astype(np.float32) / 255
    normalized = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.tensor(normalized.transpose(2, 0, 1).copy(), dtype=torch.float32)


class NativeCropCache:
    def __init__(self, session, policy):
        policy = {
            "schema": "tachin-native-rgb256-v2",
            "crop_hw": [256, 256],
            "storage": "lossless_png",
            "resize_on_read": False,
            **policy,
        }
        policy_id = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:20]
        self.policy, self.policy_id = policy, policy_id
        self.root = Path(session) / "cache/yolo_crops_v17" / policy_id

    def get(self, source_path, camera, side, stem, bbox, builder):
        source_path = Path(source_path)
        stat = source_path.stat()
        identity = {
            "source_bytes": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "bbox_source_xyxy": list(map(float, bbox)),
            "policy_id": self.policy_id,
        }
        directory = self.root / f"cam{camera}" / side
        png = directory / f"{stem}.png"
        metadata = png.with_suffix(".json")
        try:
            saved = json.loads(metadata.read_text())
            if saved["source"] == identity:
                image = cv2.imread(str(png))
                if image is not None and image.shape == (256, 256, 3):
                    result = {
                        key: torch.tensor(
                            value, dtype=torch.bool if key == "patch_valid" else torch.float32
                        )
                        for key, value in saved["camera"].items()
                    }
                    result["img"] = normalize_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    return result
        except (FileNotFoundError, KeyError, ValueError):
            pass
        result = builder()
        rgb = result["rgb_uint8"]
        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError("Native crop writer requires uint8 RGB 256x256")
        directory.mkdir(parents=True, exist_ok=True)
        descriptor = {
            "source": identity,
            "canonical_side": "left",
            "physical_side": side,
            "camera": {key: result[key].tolist() for key in FIELDS},
        }
        # Unique temporary files allow evaluation workers to request the same
        # deterministic crop concurrently. Both files are replaced atomically.
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".png", delete=False) as temp:
            temporary_png = Path(temp.name)
        try:
            if not cv2.imwrite(
                str(temporary_png),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            ):
                raise OSError(f"Cannot write crop: {temporary_png}")
            temporary_png.replace(png)
        finally:
            temporary_png.unlink(missing_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=".json", mode="w", delete=False
        ) as temp:
            json.dump(descriptor, temp)
            temporary_metadata = Path(temp.name)
        temporary_metadata.replace(metadata)
        if not (self.root / "policy.json").is_file():
            # Identical content for every worker; record the contract once.
            with tempfile.NamedTemporaryFile(
                dir=self.root, suffix=".json", mode="w", delete=False
            ) as temp:
                json.dump(self.policy, temp, indent=2)
                temporary_policy = Path(temp.name)
            temporary_policy.replace(self.root / "policy.json")
        return result
