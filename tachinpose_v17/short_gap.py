"""Bounded offline same-side box repair. No pose GT or endpoint extrapolation."""

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class ShortGapConfig:
    high_confidence: float = 0.25
    low_confidence: float = 0.10
    max_missing_frames: int = 3
    max_bracket_seconds: float = 0.15
    endpoint_iou: float = 0.10
    rescue_iou: float = 0.35
    max_center_fraction: float = 0.75
    max_size_ratio: float = 1.6
    border_margin: float = 3.0
    border_fraction: float = 0.015

    def __post_init__(self):
        if not 0 < self.low_confidence <= self.high_confidence <= 1:
            raise ValueError("Invalid confidence thresholds")
        if self.max_missing_frames < 0 or self.max_bracket_seconds <= 0:
            raise ValueError("Invalid gap limits")
        if not 0 <= self.endpoint_iou <= 1 or not 0 <= self.rescue_iou <= 1:
            raise ValueError("Invalid IoU thresholds")
        if (
            self.max_center_fraction <= 0
            or self.max_size_ratio < 1
            or self.border_margin < 0
            or not 0 <= self.border_fraction < 0.5
        ):
            raise ValueError("Invalid association limits")


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    return float(intersection / max(union, 1e-12))


def compatible(a, b, config):
    a, b = np.asarray(a), np.asarray(b)
    sa, sb = max(a[2:] - a[:2]), max(b[2:] - b[:2])
    distance = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2)
    return (
        max(sa, sb) / max(min(sa, sb), 1e-12) <= config.max_size_ratio
        and distance <= config.max_center_fraction * min(sa, sb)
        and iou(a, b) >= config.endpoint_iou
    )


def interpolate_box(a, b, weight):
    a, b = np.asarray(a), np.asarray(b)
    center = (1 - weight) * (a[:2] + a[2:]) / 2 + weight * (b[:2] + b[2:]) / 2
    size = np.exp((1 - weight) * np.log(a[2:] - a[:2]) + weight * np.log(b[2:] - b[:2]))
    return np.r_[center - size / 2, center + size / 2].tolist()


def repair_view(candidates, timestamps_ns, image_size, *, config=None, roi_valid=None):
    """One physical view; both hands remain independent anatomical classes.

    Only gaps bracketed by high-confidence observations can be repaired, and
    each gap is committed atomically after geometric validation. Low-score
    candidates never grow an unbounded track or create leading/trailing hands.
    """
    config = config or ShortGapConfig()
    n = len(candidates)
    if len(timestamps_ns) != n:
        raise ValueError("Timeline/candidate length mismatch")
    if any(int(b) <= int(a) for a, b in zip(timestamps_ns, timestamps_ns[1:])):
        raise ValueError("Camera timestamps must be increasing")
    width, height = image_size
    frames = [{} for _ in range(n)]
    events = []
    rejected = []

    def valid(box):
        a = np.asarray(box, dtype=float)
        return (
            a.shape == (4,)
            and np.isfinite(a).all()
            and (a[2:] - a[:2] > 2).all()
            and (a[:2] >= 0).all()
            and (a[2:] <= [width, height]).all()
            and (roi_valid is None or roi_valid(tuple(a.tolist())))
        )

    def interior(box):
        a = np.asarray(box)
        m = max(config.border_margin, config.border_fraction * min(image_size))
        return bool((a[:2] > m).all() and (a[2:] < [width - m, height - m]).all())

    for side in ("left", "right"):
        pools = []
        previous = None
        previous_index = -1
        for i, row in enumerate(candidates):
            pool = []
            for c in row.get(side, []):
                score = float(c["score"])
                if not np.isfinite(score) or score < config.low_confidence:
                    continue
                if not valid(c["bbox"]):
                    rejected.append(
                        {"index": i, "side": side, "reason": "invalid_roi", "score": score}
                    )
                    continue
                pool.append({"bbox": list(map(float, c["bbox"])), "score": score})
            pools.append(pool)
            high = [c for c in pool if c["score"] >= config.high_confidence]
            if not high:
                continue
            selected = max(high, key=lambda c: c["score"])
            if previous is not None and i - previous_index <= config.max_missing_frames + 1:
                nearby = [c for c in high if compatible(previous, c["bbox"], config)]
                if nearby:
                    selected = max(
                        nearby, key=lambda c: c["score"] + 0.25 * iou(previous, c["bbox"])
                    )
            frames[i][side] = {**selected, "source": "detected", "observed": True, "gap_frames": 0}
            previous, previous_index = selected["bbox"], i
        anchors = [i for i, row in enumerate(frames) if side in row]
        for left, right in zip(anchors, anchors[1:]):
            count = right - left - 1
            if not count:
                continue
            reason = None
            a, b = frames[left][side]["bbox"], frames[right][side]["bbox"]
            if count > config.max_missing_frames:
                reason = "too_long"
            elif (
                int(timestamps_ns[right]) - int(timestamps_ns[left])
            ) * 1e-9 > config.max_bracket_seconds:
                reason = "too_long_seconds"
            elif not interior(a) or not interior(b):
                reason = "border_exit_risk"
            elif not compatible(a, b, config):
                reason = "inconsistent_endpoints"
            if reason:
                events.append(
                    {
                        "side": side,
                        "start_index": left + 1,
                        "stop_index": right,
                        "frames": count,
                        "accepted": False,
                        "reason": reason,
                    }
                )
                continue
            proposed = []
            for i in range(left + 1, right):
                weight = (int(timestamps_ns[i]) - int(timestamps_ns[left])) / (
                    int(timestamps_ns[right]) - int(timestamps_ns[left])
                )
                expected = interpolate_box(a, b, weight)
                rescue = [
                    c
                    for c in pools[i]
                    if iou(c["bbox"], expected) >= config.rescue_iou
                    and compatible(c["bbox"], expected, config)
                    and interior(c["bbox"])
                ]
                if rescue:
                    chosen = max(rescue, key=lambda c: c["score"] + 0.25 * iou(c["bbox"], expected))
                    proposed.append(
                        {
                            "bbox": chosen["bbox"],
                            "score": chosen["score"],
                            "source": "rescued",
                            "observed": True,
                            "gap_frames": count,
                        }
                    )
                elif valid(expected) and interior(expected):
                    proposed.append(
                        {
                            "bbox": expected,
                            "score": None,
                            "source": "interpolated",
                            "observed": False,
                            "gap_frames": count,
                        }
                    )
                else:
                    proposed = []
                    break
            accepted = len(proposed) == count
            if accepted:
                for i, box in zip(range(left + 1, right), proposed):
                    frames[i][side] = box
            events.append(
                {
                    "side": side,
                    "start_index": left + 1,
                    "stop_index": right,
                    "frames": count,
                    "accepted": accepted,
                    "reason": "bounded_gap" if accepted else "invalid_interpolated_roi",
                }
            )
    return frames, {
        "config": asdict(config),
        "causal": False,
        "events": events,
        "rejected_candidates": rejected,
    }


def pack_stereo_tracks(stems, views):
    """Expose inference-ready cam0 tracks, retaining independent cam1 tracks."""
    result = {}
    for i, stem in enumerate(stems):
        row = {}
        for side, a in views[0][i].items():
            b = views[1][i].get(side)
            fields = {
                "bbox_cam0": a["bbox"],
                "score_cam0": a["score"],
                "view_valid": [True, b is not None],
                "bbox_source_cam0": a["source"],
                "bbox_observed_cam0": a["observed"],
                "gap_frames_cam0": a["gap_frames"],
                "track_id": side,
            }
            if b is not None:
                fields.update(
                    bbox_cam1=b["bbox"],
                    score_cam1=b["score"],
                    bbox_source_cam1=b["source"],
                    bbox_observed_cam1=b["observed"],
                    gap_frames_cam1=b["gap_frames"],
                )
            row[side] = fields
        result[stem] = row
    return result
