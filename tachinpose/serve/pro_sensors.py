"""GT-free Pro-E raw streams, aligned exactly as V17 training: past <=100 ms."""

import csv
import json
from pathlib import Path
import numpy as np
from ..geometry.wrist_frame import prepare_hand_train_sample, load_qn_compare
from ..geometry.tactile_tokens import (
    prepare_tactile_segment_tokens,
    load_attach_table,
    TACTILE_SENSOR_KEYS,
    PATCH_PAD_HW,
    FEAT_DIM,
)
from ..provenance import file_sha256

NODE_NAMES = (
    "wrist",
    "thumb_metacarpal",
    "thumb_proximal",
    "thumb_distal",
    "thumb_tip",
    *[
        f"{f}_{j}"
        for f in ("index", "middle", "ring", "little")
        for j in ("metacarpal", "proximal", "intermediate", "distal", "tip")
    ],
)


def previous(times, target):
    i = int(np.searchsorted(times, target, side="right")) - 1
    return i if i >= 0 and target - int(times[i]) <= 100_000_000 else -1


def read_stream(path, kind):
    if not path.exists():
        return None
    keys = {
        "tactile": ("timestamps", "host_time_ns"),
        "raw": ("received_timestamp_sec", "host_time_ns"),
        "skeleton": (
            "emf_received_timestamp_sec",
            "received_timestamp_sec",
            "host_time_ns",
        ),
    }[kind]
    with np.load(path, allow_pickle=False) as f:
        # Keep raw AD samples and calibration matrices compressed in the source NPZ.
        fields = f.files
        if kind == "tactile":
            fields = set(fields).intersection(keys + TACTILE_SENSOR_KEYS)
        a = {k: f[k] for k in fields}
    key = next((k for k in keys if k in a), None)
    if key is None:
        raise ValueError(f"No host timestamps in {path}")
    times = (
        a[key].astype(np.int64)
        if key.endswith("_ns")
        else np.rint(a[key].astype(np.float64) * 1e9).astype(np.int64)
    )
    if len(times) and not (np.diff(times) >= 0).all():
        raise ValueError(f"Unsorted sensor clock: {path}")
    a["times"] = times
    if kind == "skeleton":
        a["names"] = json.loads(str(a.get("metadata_json", "{}"))).get("node_names", NODE_NAMES)
        if len(a["names"]) != a["positions_local_mm"].shape[1]:
            raise ValueError(f"EMF skeleton names/shape mismatch: {path}")
    if kind == "raw":
        if "quaternions_wxyz" not in a:
            a["quaternions_wxyz"] = a["quaternions_xyzw"][..., [3, 0, 1, 2]]
    return a


def bake_pro_sensors(session, norm_stats="configs/tactile_norm_stats.json"):
    session = Path(session)
    norm_stats = Path(norm_stats)
    rows = list(csv.DictReader((session / "frames.csv").open()))
    sync = (
        json.loads((session / "sync_offsets.json").read_text())
        if (session / "sync_offsets.json").exists()
        else {}
    )
    offset = round(float(sync.get("qn_offset_ms", 0)) * 1e6)
    n, slots = len(rows), len(TACTILE_SENSOR_KEYS)
    summaries = {}
    stats = json.loads(norm_stats.read_text())
    qn_compare = load_qn_compare(sync)
    for side in ("left", "right"):
        raw = read_stream(session / f"emf_fingertips_{side}_raw.npz", "raw")
        skel = read_stream(session / f"emf_skeleton_{side}_raw.npz", "skeleton")
        tac = read_stream(session / f"tactile_raw_{side}.npz", "tactile")
        # Convert each recorded array once instead of re-casting its entire timeline per image.
        patches = {
            k: np.asarray(tac[k], dtype=np.float32)
            for k in TACTILE_SENSOR_KEYS
            if tac is not None and k in tac
        }
        attach = load_attach_table(side=side)
        data = dict(
            stem=np.array([r["stem"] for r in rows]),
            timestamp_ns=np.array([int(r["timestamp_ns"]) for r in rows], np.int64),
            joints21_qn_m=np.full((n, 21, 3), np.nan, np.float32),
            has_qn=np.zeros(n, bool),
            emf_tips_m=np.full((n, 5, 3), np.nan, np.float32),
            emf_quat_wxyz=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 5, 1)),
            emf_valid=np.zeros((n, 5), bool),
            has_emf=np.zeros(n, bool),
            tac_patch=np.zeros((n, slots, *PATCH_PAD_HW), np.float32),
            tac_patch_valid=np.zeros((n, slots, *PATCH_PAD_HW), bool),
            tac_slot_id=np.full((n, slots), -1, np.int64),
            tac_joint_idx=np.full((n, slots), -1, np.int64),
            tac_feat=np.zeros((n, slots, FEAT_DIM), np.float32),
            has_tac=np.zeros(n, bool),
        )
        for j, row in enumerate(rows):
            target = int(row["host_recv_us"]) * 1000 + offset
            ei, qi, ti = [
                previous(s["times"], target) if s is not None else -1 for s in (raw, skel, tac)
            ]
            sample = prepare_hand_train_sample(
                side=side,
                qn_pos_mm=skel["positions_local_mm"][qi] if qi >= 0 else None,
                qn_names=skel["names"] if qi >= 0 else None,
                emf_pos_mm_5x3=raw["positions_mm"][ei] if ei >= 0 else None,
                emf_quat_wxyz_5x4=raw["quaternions_wxyz"][ei] if ei >= 0 else None,
                emf_valid_5=raw["valid"][ei] if ei >= 0 else None,
                emf_frame="aligned",
                qn_compare=qn_compare,
            )
            if "joints21_qn_m" in sample:
                data["joints21_qn_m"][j] = sample["joints21_qn_m"]
                data["has_qn"][j] = np.isfinite(sample["joints21_qn_m"]).all()
            if "emf_tips_m" in sample:
                for key in ("emf_tips_m", "emf_quat_wxyz", "emf_valid"):
                    data[key][j] = sample[key]
                data["has_emf"][j] = data["emf_valid"][j].any()
            if ti >= 0:
                tok = prepare_tactile_segment_tokens(
                    patches,
                    side,
                    stats,
                    attach=attach,
                    frame_index=ti,
                )
                s = tok["n_slots"]
                for dst, src in [
                    ("tac_patch", "patch"),
                    ("tac_patch_valid", "patch_valid"),
                    ("tac_slot_id", "slot_id"),
                    ("tac_joint_idx", "joint_idx"),
                    ("tac_feat", "feat"),
                ]:
                    data[dst][j, :s] = tok[src]
                data["has_tac"][j] = tok["patch_valid"].any()
        out = session / "cache/glove_bake_v17" / side
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "glove_frames.npz", **data)
        summary = {
            label: float(data[key].mean())
            for label, key in [
                ("EMF raw", "has_emf"),
                ("EMF skeleton", "has_qn"),
                ("tactile", "has_tac"),
            ]
        }
        (out / "meta.json").write_text(
            json.dumps(
                dict(
                    bake_version="pro_v17_asof_v1",
                    causal_sensors=True,
                    max_age_ns=100_000_000,
                    norm_stats_sha256=file_sha256(norm_stats),
                    availability=summary,
                ),
                indent=2,
            )
        )
        summaries[side] = summary
    check_availability(summaries)
    return summaries


def check_availability(summaries):
    """Use time-aligned masks, not signal magnitude (zero contact is valid)."""
    missing = [
        f"{side}/{key}"
        for side in ("left", "right")
        for key in ("tactile", "EMF raw", "EMF skeleton")
        if not summaries.get(side, {}).get(key, 0) > 0
    ]
    if len(missing) == 6:
        raise ValueError(
            "NO_GLOVE_INPUT: no aligned tactile, EMF raw or EMF skeleton "
            "on either hand. Check NPZ names and host timestamps (100 ms)."
        )
    if missing:
        print(f"[warning] MISSING_GLOVE_STREAMS: {', '.join(missing)}", flush=True)
