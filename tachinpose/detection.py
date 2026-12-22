"""Glove detection in working-frame pixels for both camera views."""

from pathlib import Path

from .provenance import file_sha256


CLASS_SIDE = {0: "right", 1: "left"}


class GloveDetector:
    def __init__(self, weights, *, device="cpu"):
        import torch

        self.weights = Path(weights)
        self.device = device
        self.backend = "rt-detrv2"
        self.provenance = {"backend": self.backend, "weights_sha256": file_sha256(self.weights)}
        self.model = torch.jit.load(str(self.weights), map_location=device).eval()

    def detect(self, images, *, confidence=0.25):
        candidates = self.detect_candidates(images, confidence=confidence)
        return [{side: boxes[0] for side, boxes in row.items() if boxes} for row in candidates]

    def detect_candidates(self, images, *, confidence=0.10, max_per_side=5):
        """Keep independent per-view low-score candidates for optional tracking."""
        if max_per_side < 1 or not 0 <= confidence <= 1:
            raise ValueError("Invalid candidate limit or confidence")
        if self.backend == "rt-detrv2":
            detections = self._rt_detr_predictions(images, confidence)
        output = []
        for detections_in_view in detections:
            best = {}
            for box, score, cls in detections_in_view:
                side = CLASS_SIDE.get(int(cls))
                if side:
                    best.setdefault(side, []).append({"bbox": box, "score": score})
            output.append(
                {
                    side: sorted(boxes, key=lambda x: -x["score"])[:max_per_side]
                    for side, boxes in best.items()
                }
            )
        return output

    def _rt_detr_predictions(self, images, confidence):
        import cv2
        from PIL import Image
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        if not images:
            return
        frames, sizes = [], []
        for image in images:
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            sizes.append(rgb.size)
            frames.append(pil_to_tensor(rgb.resize((640, 640), Image.Resampling.BILINEAR)))
        with torch.inference_mode():
            original_wh = torch.tensor(sizes, device=self.device)
            batch = torch.stack(frames).to(device=self.device, dtype=torch.float32).div_(255)
            labels, boxes, scores = self.model(batch, original_wh)
            finite = torch.isfinite(boxes).all(dim=-1) & torch.isfinite(scores)
            boxes = torch.minimum(boxes.clamp_min(0), original_wh.repeat(1, 2).unsqueeze(1))
            keep = finite & (scores >= confidence) & (boxes[..., 2:] > boxes[..., :2]).all(dim=-1)
            # Transfer each batch once through the CPU before filtering per view.
            boxes, scores, labels, keep = (x.cpu() for x in (boxes, scores, labels, keep))
        for b, s, label, mask in zip(boxes, scores, labels, keep, strict=True):
            yield zip(b[mask].tolist(), s[mask].tolist(), label[mask].tolist())
