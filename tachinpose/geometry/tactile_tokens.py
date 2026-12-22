"""Tactile preprocessing for multimodal hand reconstruction (segment tokens).

Pipeline (right-hand topology)::

  tactile_{side}.npz (aligned to Qn)
    → optional left UV column-flip
    → log1p → per-slot p1/p99 normalize  (stats from train set)
    → segment tokens bound to MediaPipe-21 via schema ``attach``

Token fields per slot ``tactile_k``:

- ``joint_idx`` — anatomical 21-point attachment
- ``patch`` — padded normalized tactile signal ``[H_pad, W_pad]``
- ``patch_valid`` — bool mask of real texels
- ``feat`` — compact vector (mean/max/std/contact_frac/centroid_uv)
- ``contact`` — scalar contact score in ``[0, 1]``

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

# Slot order matches qn_tactile_split / schema flatten_order.
TACTILE_SLOT_IDS: Tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    11,
    12,
    13,
    15,
    16,
    18,
)
TACTILE_SENSOR_KEYS: Tuple[str, ...] = tuple(f"tactile_{i}" for i in TACTILE_SLOT_IDS)

# Anatomical 21-point attachment, same for both physical sides.
SEGMENT_ATTACH_21: Dict[str, int] = {
    "0": 3,
    "1": 2,
    "2": 1,
    "3": 7,
    "4": 6,
    "5": 5,
    "7": 11,
    "8": 10,
    "9": 9,
    "11": 15,
    "12": 14,
    "13": 13,
    "15": 19,
    "16": 18,
    "18": 0,
}

# Pad all patches to this (max over slots: 16×10).
PATCH_PAD_HW: Tuple[int, int] = (16, 10)

# Compact token: mean, max, std, contact_frac, cy, cx
FEAT_DIM = 6
FEAT_NAMES: Tuple[str, ...] = (
    "mean",
    "max",
    "std",
    "contact_frac",
    "centroid_y",
    "centroid_x",
)

NORM_METHOD = "log1p_p1_p99"
STATS_VERSION = 1

_DEFAULT_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "configs" / "tactile_skin"


def is_left_side(side: str) -> bool:
    return str(side).lower().startswith("l")


def mediapipe_finger_group(joint_idx: Any) -> Any:
    """Map MediaPipe-21 ``joint_idx`` → finger group id in ``{0..5}``.

    Groups: 0=thumb(1-4), 1=index(5-8), 2=middle(9-12), 3=ring(13-16),
    4=pinky(17-20), 5=wrist/other(0 or out-of-range).

    Accepts ``torch.Tensor`` or ``numpy.ndarray``; returns same type.
    """
    import torch

    if isinstance(joint_idx, torch.Tensor):
        j = joint_idx.long()
        g = torch.full_like(j, 5)
        g = torch.where((j >= 1) & (j <= 4), torch.zeros_like(j), g)
        g = torch.where((j >= 5) & (j <= 8), torch.ones_like(j), g)
        g = torch.where((j >= 9) & (j <= 12), torch.full_like(j, 2), g)
        g = torch.where((j >= 13) & (j <= 16), torch.full_like(j, 3), g)
        g = torch.where((j >= 17) & (j <= 20), torch.full_like(j, 4), g)
        return g
    arr = np.asarray(joint_idx, dtype=np.int64)
    g = np.full(arr.shape, 5, dtype=np.int64)
    g[(arr >= 1) & (arr <= 4)] = 0
    g[(arr >= 5) & (arr <= 8)] = 1
    g[(arr >= 9) & (arr <= 12)] = 2
    g[(arr >= 13) & (arr <= 16)] = 3
    g[(arr >= 17) & (arr <= 20)] = 4
    return g


def slot_key(slot_id: int | str) -> str:
    s = str(slot_id)
    return s if s.startswith("tactile_") else f"tactile_{s}"


def slot_id_from_key(key: str) -> int:
    return int(str(key).split("_")[-1])


def load_attach_table(
    schema_path: Path | str | None = None,
    *,
    side: str = "right",
) -> Dict[str, int]:
    """Read only anatomical joint attachment from sensor collection schemas."""
    path: Optional[Path]
    if schema_path is not None:
        path = Path(schema_path)
    else:
        hand = "left" if is_left_side(side) else "right"
        path = _DEFAULT_SCHEMA_DIR / f"tactile_skin.schema.{hand}.json"
    out = {slot_key(k): v for k, v in SEGMENT_ATTACH_21.items()}
    if path is not None and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        sensors = data.get("sensors") or {}
        for sid, spec in sensors.items():
            attach = spec.get("attach")
            if attach is None or len(attach) < 2:
                continue
            out[slot_key(sid)] = int(attach[1])
    return out


def mirror_patch_uv_to_right(patch: np.ndarray, *, side: str) -> np.ndarray:
    """Left hand: flip columns so ulnar/radial matches right topology."""
    arr = np.asarray(patch, dtype=np.float32)
    if not is_left_side(side):
        return arr
    if arr.ndim == 2:
        return arr[:, ::-1].copy()
    if arr.ndim == 3:
        return arr[:, :, ::-1].copy()
    raise ValueError(f"patch ndim must be 2 or 3, got {arr.shape}")


def _log1p_pos(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(x, dtype=np.float64), 0.0))


def normalize_log1p_p1p99(
    patch: np.ndarray,
    p1: float,
    p99: float,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """``(log1p(x) - p1) / (p99 - p1)`` with stats on the log1p domain."""
    y = _log1p_pos(patch)
    lo = float(p1)
    hi = float(p99)
    scale = max(hi - lo, float(eps))
    return ((y - lo) / scale).astype(np.float32)


def default_slot_stats() -> Dict[str, Dict[str, float]]:
    """Identity-ish fallback: p1=0, p99=log1p(1) so raw≈1 → ~1 after norm."""
    return {
        slot_key(s): {"p1": 0.0, "p99": float(np.log1p(1.0)), "n": 0.0} for s in TACTILE_SLOT_IDS
    }


def load_norm_stats(path: Path | str | Mapping[str, Any] | None) -> Dict[str, Dict[str, float]]:
    base = default_slot_stats()
    if path is None:
        return base
    if isinstance(path, Mapping):
        data = path
    else:
        p = Path(path)
        if not p.is_file():
            return base
        data = json.loads(p.read_text(encoding="utf-8"))
    slots = data.get("slots") if isinstance(data, dict) else None
    if not isinstance(slots, dict):
        return base
    for k, v in slots.items():
        key = slot_key(k)
        if not isinstance(v, dict):
            continue
        base[key] = {
            "p1": float(v.get("p1", 0.0)),
            "p99": float(v.get("p99", np.log1p(1.0))),
            "n": float(v.get("n", 0.0)),
        }
    return base


def pad_patch(
    patch: np.ndarray,
    hw: Tuple[int, int] = PATCH_PAD_HW,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pad/crop to ``hw``; return (padded, valid_mask)."""
    h_pad, w_pad = int(hw[0]), int(hw[1])
    src = np.asarray(patch, dtype=np.float32)
    if src.ndim != 2:
        raise ValueError(f"expected [H,W], got {src.shape}")
    h, w = int(src.shape[0]), int(src.shape[1])
    out = np.zeros((h_pad, w_pad), dtype=np.float32)
    valid = np.zeros((h_pad, w_pad), dtype=bool)
    h_c = min(h, h_pad)
    w_c = min(w, w_pad)
    out[:h_c, :w_c] = src[:h_c, :w_c]
    valid[:h_c, :w_c] = True
    return out, valid


def compact_feat_from_norm_patch(
    patch_norm: np.ndarray,
    valid: np.ndarray,
    *,
    contact_thr: float = 0.0,
) -> np.ndarray:
    """Build ``FEAT_DIM`` vector from a normalized patch + valid mask."""
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    m = np.asarray(valid, dtype=bool)
    if not np.any(m):
        return feat
    v = np.asarray(patch_norm, dtype=np.float32)[m]
    feat[0] = float(np.mean(v))
    feat[1] = float(np.max(v))
    feat[2] = float(np.std(v)) if v.size > 1 else 0.0
    contact = v > float(contact_thr)
    feat[3] = float(np.mean(contact.astype(np.float32)))
    # centroid in normalized [0,1] patch coords (valid cells only)
    ys, xs = np.nonzero(m)
    w = np.maximum(np.asarray(patch_norm, dtype=np.float32)[m], 0.0)
    wsum = float(np.sum(w))
    if wsum > 1e-8:
        feat[4] = float(np.sum(ys * w) / wsum / max(patch_norm.shape[0] - 1, 1))
        feat[5] = float(np.sum(xs * w) / wsum / max(patch_norm.shape[1] - 1, 1))
    else:
        feat[4] = float(np.mean(ys) / max(patch_norm.shape[0] - 1, 1))
        feat[5] = float(np.mean(xs) / max(patch_norm.shape[1] - 1, 1))
    return feat


def process_patch(
    patch: np.ndarray,
    side: str,
    slot_stats: Mapping[str, Mapping[str, float]],
    key: str,
    *,
    contact_thr: float = 0.0,
    pad_hw: Tuple[int, int] = PATCH_PAD_HW,
) -> Dict[str, Any]:
    """Mirror → log1p p1/p99 norm → pad → compact feat."""
    st = (
        slot_stats.get(key)
        or slot_stats.get(slot_key(key))
        or {
            "p1": 0.0,
            "p99": float(np.log1p(1.0)),
        }
    )
    mirrored = mirror_patch_uv_to_right(patch, side=side)
    norm = normalize_log1p_p1p99(mirrored, float(st["p1"]), float(st["p99"]))
    padded, valid = pad_patch(norm, pad_hw)
    # pressure channel: clip negatives (below p1) to 0 for encoder friendliness
    pressure = np.clip(padded, 0.0, None)
    feat = compact_feat_from_norm_patch(pressure, valid, contact_thr=contact_thr)
    contact = float(feat[3])
    return {
        "patch": pressure,
        "patch_valid": valid,
        "feat": feat,
        "contact": contact,
        "shape_hw": (int(mirrored.shape[0]), int(mirrored.shape[1])),
    }


def prepare_tactile_segment_tokens(
    patches: Mapping[str, np.ndarray],
    side: str,
    norm_stats: Mapping[str, Mapping[str, float]] | Path | str | None = None,
    *,
    frame_index: Optional[int] = None,
    attach: Optional[Mapping[str, int]] = None,
    contact_thr: float = 0.0,
    pad_hw: Tuple[int, int] = PATCH_PAD_HW,
) -> Dict[str, Any]:
    """Build segment-token batch for one hand frame (or stack if frame_index is None and T=1).

    ``patches[key]`` is ``[H,W]`` or ``[T,H,W]``. If ``[T,H,W]``, ``frame_index`` is required
    (or T must be 1).
    """
    stats = load_norm_stats(norm_stats)
    attach_tbl = dict(attach) if attach is not None else load_attach_table(side=side)

    slot_ids: List[int] = []
    joint_idx: List[int] = []
    patches_out: List[np.ndarray] = []
    valids: List[np.ndarray] = []
    feats: List[np.ndarray] = []
    contacts: List[float] = []
    shape_hws: List[Tuple[int, int]] = []

    for sid in TACTILE_SLOT_IDS:
        key = slot_key(sid)
        raw = patches.get(key)
        if raw is None:
            continue
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            if frame_index is None:
                if arr.shape[0] != 1:
                    raise ValueError(f"{key}: [T,H,W] requires frame_index (T={arr.shape[0]})")
                frame = arr[0]
            else:
                frame = arr[int(frame_index)]
        elif arr.ndim == 2:
            frame = arr
        else:
            raise ValueError(f"{key}: bad shape {arr.shape}")

        proc = process_patch(frame, side, stats, key, contact_thr=contact_thr, pad_hw=pad_hw)
        joint_i = attach_tbl.get(key, SEGMENT_ATTACH_21.get(str(sid), 0))
        slot_ids.append(int(sid))
        joint_idx.append(int(joint_i))
        patches_out.append(proc["patch"])
        valids.append(proc["patch_valid"])
        feats.append(proc["feat"])
        contacts.append(float(proc["contact"]))
        shape_hws.append(proc["shape_hw"])

    n = len(slot_ids)
    h_pad, w_pad = int(pad_hw[0]), int(pad_hw[1])
    return {
        "frame": "tactile_segment_tokens_right",
        "side_src": str(side).lower(),
        "mirrored_to_right": bool(is_left_side(side)),
        "norm_method": NORM_METHOD,
        "feat_names": list(FEAT_NAMES),
        "n_slots": n,
        "slot_id": np.asarray(slot_ids, dtype=np.int64),
        "joint_idx": np.asarray(joint_idx, dtype=np.int64),
        "patch": (
            np.stack(patches_out, axis=0) if n else np.zeros((0, h_pad, w_pad), dtype=np.float32)
        ),
        "patch_valid": (np.stack(valids, axis=0) if n else np.zeros((0, h_pad, w_pad), dtype=bool)),
        "feat": np.stack(feats, axis=0) if n else np.zeros((0, FEAT_DIM), dtype=np.float32),
        "contact": np.asarray(contacts, dtype=np.float32),
        "shape_hw": np.asarray(shape_hws, dtype=np.int64),
    }
