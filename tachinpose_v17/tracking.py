"""Collect independent stereo candidates and repair bounded offline box gaps."""

import csv
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import cv2
import numpy as np
from gem.common.fisheye import FisheyeCamera, perspective_crop
from tachinpose_v17.data import calibration, CROP_EDGE_SCALE
from tachinpose_v17.short_gap import ShortGapConfig, repair_view, pack_stereo_tracks


def track_session(session, detector, *, batch_size=8, max_missing_frames=3):
    """Write tracked stereo detections in an isolated session and return the report."""
    session = Path(session)
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    target = session / "cache/v17_detections.json"
    if target.exists():
        raise FileExistsError(f"Use an isolated session; refusing to overwrite {target}")
    rows = list(csv.DictReader((session / "frames.csv").open()))
    if not rows:
        raise ValueError("Empty camera timeline")
    stems = [r["stem"] for r in rows]
    times = [int(r["timestamp_ns"]) for r in rows]
    cams, _, size, _ = calibration(session)
    config = replace(ShortGapConfig(), max_missing_frames=max_missing_frames)
    candidates = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        images = []
        for row in batch:
            for v in (0, 1):
                path = session / f"cam{v}" / f"{row['stem']}.jpg"
                if not path.exists():
                    path = path.with_suffix(".png")
                image = cv2.imread(str(path))
                if image is None:
                    raise FileNotFoundError(path)
                if image.shape[:2] != (size[1], size[0]):
                    raise ValueError("Image/calibration size mismatch")
                images.append(image)
        found = detector.detect_candidates(images, confidence=config.low_confidence)
        candidates.extend([[found[2 * i], found[2 * i + 1]] for i in range(len(batch))])
        if start % 160 == 0:
            print(f"[candidates] {start}/{len(rows)}", flush=True)
    saved = {
        "schema": "tachin-v17-stereo-candidates-v1",
        "stems": stems,
        "image_size": list(size),
        "confidence": config.low_confidence,
        "weights_sha256": detector.provenance["weights_sha256"],
        "detector": detector.provenance,
        "frames": candidates,
    }
    if len(candidates) != len(rows):
        raise ValueError("Candidate length mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    candidate_path = target.with_name("v17_detection_candidates.json")
    candidate_path.write_text(json.dumps(saved) + "\n")
    blank = np.zeros((1, 1, 3), np.uint8)
    view_tracks = []
    reports = []
    for v in (0, 1):
        camera = FisheyeCamera(*cams[v], *size)

        @lru_cache(maxsize=20000)
        def roi_valid(box):
            x0, y0, x1, y1 = box
            square = np.array(
                [(x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * CROP_EDGE_SCALE]
            )
            try:
                perspective_crop(blank, square, camera, 256)
            except (ValueError, np.linalg.LinAlgError):
                return False
            return True

        tracks, report = repair_view(
            [c[v] for c in candidates], times, size, config=config, roi_valid=roi_valid
        )
        view_tracks.append(tracks)
        reports.append(report)
        print(
            f"[tracking] cam{v}: {sum(e['accepted'] for e in report['events'])} gaps accepted",
            flush=True,
        )
    payload = {
        "schema": "tachin-v17-detections-v1",
        "tracking_schema": "bounded-short-gap-v1",
        "gt_filter": False,
        "causal": False,
        "class_side": {"0": "right", "1": "left"},
        "weights_sha256": saved["weights_sha256"],
        "candidate_cache": str(candidate_path.resolve()),
        "detector": saved.get("detector", {"weights_sha256": saved["weights_sha256"]}),
        "frames": pack_stereo_tracks(stems, view_tracks),
        "independent_view_tracks": {
            f"cam{v}": dict(zip(stems, tracks)) for v, tracks in enumerate(view_tracks)
        },
        "tracking_reports": reports,
        "timestamp_ns": times,
    }
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(payload))
    temporary.replace(target)
    return payload
