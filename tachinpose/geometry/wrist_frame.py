"""Right-hand anatomical wrist frame for multimodal hand tracking.

Training convention (``F_wrist^R`` / ``wrist_anat_right``):

- Origin: wrist
- **+Z**: wrist → middle MCP (finger extension)
- **+X**: thumb side in the palm plane
- **+Y**: palm normal ``Z × X`` (right-handed)
- **Left hands**: ``palm_rotation`` already puts each hand's thumb on **+X**.
  Chirality left→right is then ``(x, y, z) → (x, −y, z)`` (flip palm normal)
  so +Y is out-of-palm for both. (Camera-space left crops still use image /
  cam **X** flip separately when feeding a right-hand vision backbone.)

Sensor alignment (Qn / EMF) is **not** a network feature: bake
``sync_offsets.json → qn_compare`` (axes permute + optional roll about +Z)
in the dataset pipeline. Qn / EMF use the **same palm-based** wrist frame as
Nokov (``palm_rotation_from_joints21``), not tip-canonicalize — tip-based
frames tilt when MCP flexes and fake CMC motion.

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

JOINT_WRIST = 0
JOINT_THUMB_CMC = 1
JOINT_THUMB_MCP = 2
JOINT_MIDDLE_MCP = 9

TRAIN_FRAME_NAME = "wrist_anat_right"
TRAIN_FRAME_AXES = (
    "+X thumb (palm plane), +Y palm-out (Z×X), +Z wrist→middle MCP; "
    "left→right via (x,y,z)→(x,-y,z) after per-hand world→wrist"
)

# tip-canonical (tips→+X, palm~+Z, handedness-aware) → anatomical wrist.
# tip.x = finger = anat.z; tip.y = thumb = anat.x; tip.z = palm = anat.y
R_TIP_TO_ANAT = np.asarray(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Raw anatomical 21-point names (same order as eval_sync_mocap_qn.JOINT21_NAMES).
JOINT21_NAMES: Tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)

# Qn OpenXR-ish 25 → 21 (skip long-finger metacarpals).
QN25_TO_21: Tuple[str, ...] = (
    "wrist",
    "thumb_metacarpal",
    "thumb_proximal",
    "thumb_distal",
    "thumb_tip",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "little_proximal",
    "little_intermediate",
    "little_distal",
    "little_tip",
)

# Nokov 26-seg → 21; wrist = idx21 (seg22), skip colocated finger-root dups.
NOKOV26_TO_21: Tuple[int, ...] = (
    21,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    20,
    22,
    23,
    24,
    25,
)

DEFAULT_QN_COMPARE: Dict[str, Any] = {
    "axes": "xyz",
    # Palm bake: roll about anat +Z (CCW+). Right −20 / left −5.
    "roll_right_deg": -20.0,
    "roll_left_deg": -5.0,
    # EMF tip cloud is wrist-local but NOT the same axes as Qn skeleton.
    # Default extrinsics put EMF into Qn skeleton frame before shared palm bake:
    #   right: Ry(−90); left: Rz(180)@Ry(−90) written as token order ry-90,rz180
    #   (parser left-multiplies each token → R = Rz180 @ Ry(−90)).
    # Override via emf_to_qn / emf_to_qn_left.
    "emf_to_qn": "ry-90",
    "emf_to_qn_left": "ry-90,rz180",
}


def _normalize(v: np.ndarray, eps: float = 1e-9) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < eps or not np.isfinite(n):
        return None
    return v / n


def is_left_side(side: str) -> bool:
    return str(side).lower().startswith("l")


def parse_axes_perm(spec: str) -> Tuple[int, int, int]:
    s = str(spec).strip().lower()
    if len(s) != 3 or set(s) != {"x", "y", "z"}:
        raise ValueError(f"bad axes {spec!r}; expected permutation of xyz")
    return ("xyz".index(s[0]), "xyz".index(s[1]), "xyz".index(s[2]))


def _apply_qn_compare_block(out: Dict[str, Any], block: Mapping[str, Any]) -> None:
    """Merge axes / roll_* / emf_to_qn from a flat ``qn_compare``-like mapping."""
    if block.get("axes") is not None:
        out["axes"] = str(block["axes"]).strip().lower()
    # Use `is not None` so roll=0.0 is kept (truthiness would drop it).
    if block.get("roll_right_deg") is not None:
        out["roll_right_deg"] = float(block["roll_right_deg"])
    if block.get("roll_left_deg") is not None:
        out["roll_left_deg"] = float(block["roll_left_deg"])
    if block.get("emf_to_qn") is not None:
        out["emf_to_qn"] = str(block["emf_to_qn"]).strip().lower()
    if block.get("emf_to_qn_left") is not None:
        out["emf_to_qn_left"] = str(block["emf_to_qn_left"]).strip().lower()


def load_qn_compare(session_or_json: Path | Mapping[str, Any] | None = None) -> Dict[str, Any]:
    """Load ``qn_compare`` from session ``sync_offsets.json`` or a mapping.

    Accepts either:
    - a session dir / ``sync_offsets.json`` path,
    - a full offsets dict with nested ``qn_compare``, or
    - a **flat** dict ``{axes, roll_*, emf_to_qn*}`` (as returned by
      ``load_qn_compare_align`` / CLI overrides).
    """
    out = {
        "axes": str(DEFAULT_QN_COMPARE["axes"]),
        "roll_right_deg": float(DEFAULT_QN_COMPARE["roll_right_deg"]),
        "roll_left_deg": float(DEFAULT_QN_COMPARE["roll_left_deg"]),
        "emf_to_qn": str(DEFAULT_QN_COMPARE["emf_to_qn"]),
        "emf_to_qn_left": str(DEFAULT_QN_COMPARE["emf_to_qn_left"]),
    }
    data: Mapping[str, Any]
    if session_or_json is None:
        return out
    if isinstance(session_or_json, Mapping):
        data = session_or_json
    else:
        path = Path(session_or_json)
        if path.is_dir():
            path = path / "sync_offsets.json"
        if not path.is_file():
            return out
        data = json.loads(path.read_text(encoding="utf-8"))
    block = data.get("qn_compare")
    if isinstance(block, dict):
        _apply_qn_compare_block(out, block)
    elif any(
        k in data
        for k in ("axes", "roll_right_deg", "roll_left_deg", "emf_to_qn", "emf_to_qn_left")
    ):
        _apply_qn_compare_block(out, data)
    return out


def train_frame_metadata(qn_compare: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    qc = load_qn_compare(qn_compare)
    return {
        "name": TRAIN_FRAME_NAME,
        "axes": TRAIN_FRAME_AXES,
        "mirror_left": "(x,y,z)->(x,-y,z) after per-hand world→wrist (unify palm-out)",
        "qn_compare": {
            "axes": str(qc["axes"]),
            "roll_right_deg": float(qc["roll_right_deg"]),
            "roll_left_deg": float(qc["roll_left_deg"]),
            "emf_to_qn": str(qc["emf_to_qn"]),
            "emf_to_qn_left": str(qc["emf_to_qn_left"]),
        },
        "tip_to_anat": R_TIP_TO_ANAT.tolist(),  # legacy; bake no longer uses tip→anat
        "apply": (
            "nokov: world→palm R→mirror_Y; "
            "qn: axes→palm R→mirror_Y→roll_Z; "
            "emf: axes→emf_to_qn→same palm R→mirror_Y→roll_Z (tips+quat)"
        ),
    }


def palm_rotation_from_joints21(joints_world: np.ndarray) -> Optional[np.ndarray]:
    """Orthonormal R (3,3); columns = local axes in world. Same as hand_joints."""
    j = np.asarray(joints_world, dtype=np.float64).reshape(-1, 3)
    if j.shape[0] < 21:
        return None
    wrist = j[JOINT_WRIST]
    middle = j[JOINT_MIDDLE_MCP]
    thumb = j[JOINT_THUMB_CMC]
    if not np.isfinite(thumb).all():
        thumb = j[JOINT_THUMB_MCP]
    if not (np.isfinite(wrist).all() and np.isfinite(middle).all() and np.isfinite(thumb).all()):
        return None
    z = _normalize(middle - wrist)
    if z is None:
        return None
    x_raw = thumb - wrist
    x = _normalize(x_raw - z * float(np.dot(x_raw, z)))
    if x is None:
        return None
    y = _normalize(np.cross(z, x))
    if y is None:
        return None
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def world_to_wrist_local(
    joints_world: np.ndarray,
    R_world_from_local: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """``p_local = R.T @ (p_world - wrist)``. Returns (joints_local [21,3], R or None)."""
    j = np.asarray(joints_world, dtype=np.float64).reshape(21, 3).copy()
    R = R_world_from_local
    if R is None:
        R = palm_rotation_from_joints21(j)
    if R is None:
        out = j - j[JOINT_WRIST]
        return out, None
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    wrist = j[JOINT_WRIST]
    out = (j - wrist) @ R
    return out, R


def mirror_left_to_right_local(joints_local: np.ndarray) -> np.ndarray:
    """Chirality in per-hand anatomical wrist frame: flip palm normal (Y).

    ``palm_rotation_from_joints21`` already aims +X at that hand's thumb and +Z
    at middle MCP. For the left hand, +Y ends up into the palm; flipping Y makes
    +Y palm-out like the right hand. Do **not** flip X here (that is the
    camera-space left-crop convention).
    """
    j = np.asarray(joints_local, dtype=np.float64).copy()
    j[..., 1] *= -1.0
    return j


def to_train_wrist_right(
    joints_world: np.ndarray,
    side: str,
    R_world_from_local: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """World 21 joints → ``F_wrist^R`` (left mirrored)."""
    local, R = world_to_wrist_local(joints_world, R_world_from_local)
    if is_left_side(side):
        local = mirror_left_to_right_local(local)
    return local, R


def tip_canonical_to_anat(pts_tip: np.ndarray) -> np.ndarray:
    """Map tip-canonical points into anatomical wrist coordinates."""
    p = np.asarray(pts_tip, dtype=np.float64)
    return p @ R_TIP_TO_ANAT.T


def roll_about_x(pts: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(float(deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    return np.asarray(pts, dtype=np.float64) @ R.T


def roll_about_z(pts: np.ndarray, deg: float) -> np.ndarray:
    """CCW+ about anat +Z (wrist→middle MCP / finger axis)."""
    a = np.deg2rad(float(deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.asarray(pts, dtype=np.float64) @ R.T


def _roll_Rz(deg: float) -> np.ndarray:
    a = np.deg2rad(float(deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _roll_Ry(deg: float) -> np.ndarray:
    a = np.deg2rad(float(deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _roll_Rx(deg: float) -> np.ndarray:
    a = np.deg2rad(float(deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def parse_emf_to_qn_spec(spec: str) -> np.ndarray:
    """Parse extrinsic like ``\"ry-90\"`` or ``\"ry-90,rz180\"``.

    Comma tokens apply left-to-right on column vectors via left-multiply
    (``ry-90,rz180`` → ``R = Rz(180) @ Ry(-90)``). Tokens: optional ``r``,
    axis ``x|y|z``, signed degrees.
    """
    R = np.eye(3, dtype=np.float64)
    for tok in str(spec).strip().lower().replace(" ", "").split(","):
        if not tok or tok in {"i", "eye", "none"}:
            continue
        t = tok[1:] if tok.startswith("r") and len(tok) > 1 else tok
        if not t or t[0] not in "xyz":
            raise ValueError(f"bad emf_to_qn token {tok!r}; use rx/ry/rz±deg")
        axis = t[0]
        deg = float(t[1:])
        if axis == "x":
            R = _roll_Rx(deg) @ R
        elif axis == "y":
            R = _roll_Ry(deg) @ R
        else:
            R = _roll_Rz(deg) @ R
    return R


def emf_to_qn_R(
    side: str,
    qn_compare: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Fixed rotation: EMF wrist-local → Qn skeleton wrist-local (before palm bake)."""
    qc = load_qn_compare(qn_compare)
    if is_left_side(side):
        spec = (
            qc.get("emf_to_qn_left") or qc.get("emf_to_qn") or DEFAULT_QN_COMPARE["emf_to_qn_left"]
        )
    else:
        spec = qc.get("emf_to_qn") or DEFAULT_QN_COMPARE["emf_to_qn"]
    return parse_emf_to_qn_spec(str(spec))


def apply_palm_train_points(
    pts_m: np.ndarray,
    wrist_m: np.ndarray,
    R_palm: np.ndarray,
    side: str,
    roll_deg: float,
) -> np.ndarray:
    """Sensor/world points → train wrist: palm R → left Y-mirror → roll about +Z.

    Shared by Qn skeleton and EMF tip positions so 6DoF follows the same twist.
    Row form: ``p_local = ((p - w) @ R_palm)`` then mirror / ``roll_about_z``.
    """
    w = np.asarray(wrist_m, dtype=np.float64).reshape(3)
    R = np.asarray(R_palm, dtype=np.float64).reshape(3, 3)
    pts = np.asarray(pts_m, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 3)
    local = (pts - w.reshape(1, 3)) @ R
    if is_left_side(side):
        local = mirror_left_to_right_local(local)
    if abs(float(roll_deg)) > 1e-12:
        local = roll_about_z(local, roll_deg)
    return local.reshape(3) if single else local


def apply_palm_train_R(
    R_sensor_from_body: np.ndarray,
    R_palm: np.ndarray,
    side: str,
    roll_deg: float,
) -> np.ndarray:
    """Orientation companion to ``apply_palm_train_points`` (column: v' = R @ v_body).

    Roll uses **left-multiply** ``Rz @ R`` to match ``roll_about_z`` on points —
    not similarity ``Rz @ R @ Rz.T`` (that left tip RGB stuck while tips moved).
    Left Y-mirror keeps conjugation ``M @ R @ M`` (SO(3) + matches prior bake).
    """
    R_p = np.asarray(R_palm, dtype=np.float64).reshape(3, 3)
    R = R_p.T @ np.asarray(R_sensor_from_body, dtype=np.float64).reshape(3, 3)
    if is_left_side(side):
        R = _mirror_y_R(R)
    if abs(float(roll_deg)) > 1e-12:
        R = _roll_Rz(roll_deg) @ R
    return R


def _canonicalize_tip(
    pts_m: np.ndarray,
    wrist_i: int,
    tip_indices: Sequence[int],
    palm_a: int,
    palm_b: int,
    *,
    side: str,
) -> np.ndarray:
    """Wrist-center; tips → +X; palm ~ +Z (handedness-aware)."""
    pts = np.asarray(pts_m, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return pts
    if 0 <= wrist_i < n and np.isfinite(pts[wrist_i]).all():
        wrist = pts[wrist_i].astype(np.float64)
    else:
        ok = np.isfinite(pts).all(axis=1)
        wrist = np.nanmean(pts[ok], axis=0) if np.any(ok) else np.zeros(3, dtype=np.float64)
    tip_dirs = []
    for i in tip_indices:
        ii = int(i)
        if 0 <= ii < n and np.isfinite(pts[ii]).all():
            tip_dirs.append(pts[ii] - wrist)
    if not tip_dirs:
        return pts - wrist
    x = np.mean(np.stack(tip_dirs, axis=0), axis=0)
    xn = float(np.linalg.norm(x))
    if xn < 1e-8:
        return pts - wrist
    x = x / xn
    if (
        0 <= int(palm_a) < n
        and 0 <= int(palm_b) < n
        and np.isfinite(pts[int(palm_a)]).all()
        and np.isfinite(pts[int(palm_b)]).all()
    ):
        across = pts[int(palm_a)] - pts[int(palm_b)]
    else:
        across = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if is_left_side(side):
        across = -across
    z = np.cross(across, x)
    zn = float(np.linalg.norm(z))
    if zn < 1e-8:
        return pts - wrist
    z = z / zn
    y = np.cross(z, x)
    yn = float(np.linalg.norm(y))
    if yn < 1e-8:
        return pts - wrist
    y = y / yn
    z = np.cross(x, y)
    R = np.column_stack([x, y, z])
    if float(np.linalg.det(R)) < 0.0:
        R[:, 1] *= -1.0
    return (pts - wrist) @ R


def qn25_to_joints21_m(pos_mm: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Qn skeleton [N,3] mm → raw21 m."""
    name_to_i = {str(n): i for i, n in enumerate(names)}
    out = np.full((21, 3), np.nan, dtype=np.float64)
    pos = np.asarray(pos_mm, dtype=np.float64)
    for j, qn_name in enumerate(QN25_TO_21):
        i = name_to_i.get(qn_name)
        if i is None or i >= pos.shape[0]:
            continue
        p = pos[i]
        if np.isfinite(p).all():
            out[j] = p * 1e-3
    return out


def qn_sensor_joints21_m(
    pos_mm: np.ndarray,
    names: Sequence[str],
    qn_compare: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Qn mm → raw21 m with ``qn_compare.axes`` permute (sensor extrinsic only)."""
    qc = load_qn_compare(qn_compare)
    axes = parse_axes_perm(str(qc["axes"]))
    j21 = qn25_to_joints21_m(pos_mm, names)
    out = np.full_like(j21, np.nan)
    for i in range(j21.shape[0]):
        if np.isfinite(j21[i]).all():
            out[i] = j21[i][list(axes)]
    return out


def qn_palm_basis(
    pos_mm: np.ndarray,
    names: Sequence[str],
    qn_compare: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Qn mm → (joints21_sensor_m, wrist_m, R_palm). ``R_palm`` may be None."""
    qc = load_qn_compare(qn_compare)
    j21 = qn_sensor_joints21_m(pos_mm, names, qc)
    wrist = (
        j21[JOINT_WRIST].astype(np.float64)
        if np.isfinite(j21[JOINT_WRIST]).all()
        else np.zeros(3, dtype=np.float64)
    )
    return j21, wrist, palm_rotation_from_joints21(j21)


def qn_to_train_wrist_right(
    pos_mm: np.ndarray,
    names: Sequence[str],
    side: str,
    qn_compare: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Raw Qn skeleton (mm) → ``F_wrist^R`` via palm frame (same chain as EMF).

    axes permute → ``palm_rotation_from_joints21`` → left Y-mirror → roll about
    anat +Z (``qn_compare.roll_*``). Same helpers as ``emf_6dof_to_train_wrist_right``.
    """
    qc = load_qn_compare(qn_compare)
    roll = float(qc["roll_right_deg"] if not is_left_side(side) else qc["roll_left_deg"])
    j21, wrist, R_palm = qn_palm_basis(pos_mm, names, qc)
    if R_palm is None:
        local, _ = to_train_wrist_right(j21, side)
        if abs(roll) > 1e-12:
            local = roll_about_z(local, roll)
        return local
    return apply_palm_train_points(j21, wrist, R_palm, side, roll)


def _axes_perm_matrix(axes: Tuple[int, int, int]) -> np.ndarray:
    """Permutation matrix P s.t. v_new = P @ v_old (and R_new = P @ R_old @ P.T)."""
    P = np.zeros((3, 3), dtype=np.float64)
    for i, a in enumerate(axes):
        P[i, int(a)] = 1.0
    return P


def _quat_wxyz_to_R(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12 or not np.isfinite(n):
        return np.eye(3, dtype=np.float64)
    w, x, y, z = (q / n).tolist()
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w, x, y, z = (
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (
            (R[2, 1] - R[1, 2]) / s,
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
        )
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (
            (R[0, 2] - R[2, 0]) / s,
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
        )
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        )
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _mirror_y_R(R: np.ndarray) -> np.ndarray:
    """Points (x,y,z)→(x,-y,z): R' = M @ R @ M with M=diag(1,-1,1)."""
    M = np.diag([1.0, -1.0, 1.0]).astype(np.float64)
    return M @ np.asarray(R, dtype=np.float64) @ M


def _tip_canon_R(
    pts_m: np.ndarray,
    wrist_i: int,
    tip_indices: Sequence[int],
    palm_a: int,
    palm_b: int,
    *,
    side: str,
) -> Optional[np.ndarray]:
    """Same basis as ``_canonicalize_tip``; returns R with p_tip = (p - w) @ R."""
    pts = np.asarray(pts_m, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return None
    if 0 <= wrist_i < n and np.isfinite(pts[wrist_i]).all():
        wrist = pts[wrist_i].astype(np.float64)
    else:
        ok = np.isfinite(pts).all(axis=1)
        wrist = np.nanmean(pts[ok], axis=0) if np.any(ok) else np.zeros(3)
    tip_dirs = []
    for i in tip_indices:
        ii = int(i)
        if 0 <= ii < n and np.isfinite(pts[ii]).all():
            tip_dirs.append(pts[ii] - wrist)
    if not tip_dirs:
        return None
    x = np.mean(np.stack(tip_dirs, axis=0), axis=0)
    xn = float(np.linalg.norm(x))
    if xn < 1e-8:
        return None
    x = x / xn
    if (
        0 <= int(palm_a) < n
        and 0 <= int(palm_b) < n
        and np.isfinite(pts[int(palm_a)]).all()
        and np.isfinite(pts[int(palm_b)]).all()
    ):
        across = pts[int(palm_a)] - pts[int(palm_b)]
    else:
        across = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if is_left_side(side):
        across = -across
    z = np.cross(across, x)
    zn = float(np.linalg.norm(z))
    if zn < 1e-8:
        return None
    z = z / zn
    y = np.cross(z, x)
    yn = float(np.linalg.norm(y))
    if yn < 1e-8:
        return None
    y = y / yn
    z = np.cross(x, y)
    R = np.column_stack([x, y, z])
    if float(np.linalg.det(R)) < 0.0:
        R[:, 1] *= -1.0
    return R


def pack_emf_raw_6dof(
    pos_mm_5x3: np.ndarray,
    quat_wxyz_5x4: Optional[np.ndarray] = None,
    valid_5: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Sensor-native 5×6DoF (meters + wxyz). No qn_compare / canonicalize.

    Use as ``emf_frame="raw"`` model input — network sees glove axes as logged.
    """
    pos = np.asarray(pos_mm_5x3, dtype=np.float64).reshape(5, 3) * 1e-3
    pos_ok = np.isfinite(pos).all(axis=1)
    if quat_wxyz_5x4 is None:
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1))
    else:
        quat = np.asarray(quat_wxyz_5x4, dtype=np.float64).reshape(5, 4).copy()
        quat_ok = np.isfinite(quat).all(axis=1) & (np.linalg.norm(quat, axis=1) > 1e-8)
        quat[~quat_ok] = np.array([1.0, 0.0, 0.0, 0.0])
        n = np.linalg.norm(quat, axis=1, keepdims=True).clip(min=1e-12)
        quat = quat / n
    valid = pos_ok.copy()
    if valid_5 is not None:
        valid = valid & np.asarray(valid_5, dtype=bool).reshape(5)
    return {
        "emf_tips_m": pos.astype(np.float64),
        "emf_quat_wxyz": quat.astype(np.float64),
        "emf_valid": valid.astype(bool),
        "emf_frame": np.asarray("raw"),
    }


def emf_6dof_to_train_wrist_right(
    pos_mm_5x3: np.ndarray,
    side: str,
    qn_compare: Optional[Mapping[str, Any]] = None,
    *,
    quat_wxyz_5x4: Optional[np.ndarray] = None,
    valid_5: Optional[np.ndarray] = None,
    wrist_mm: Optional[Sequence[float]] = None,
    qn_pos_mm: Optional[np.ndarray] = None,
    qn_names: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """5×6DoF EMF → ``wrist_anat_right`` (pos + quat + valid).

    **Same** palm + mirror + roll chain as ``qn_to_train_wrist_right`` (via
    ``apply_palm_train_points`` / ``apply_palm_train_R``). Palm R prefer Qn
    skeleton; else weak tip-cloud fallback.
    """
    qc = load_qn_compare(qn_compare)
    axes = parse_axes_perm(str(qc["axes"]))
    roll = float(qc["roll_right_deg"] if not is_left_side(side) else qc["roll_left_deg"])
    P = _axes_perm_matrix(axes)
    R_e2q = emf_to_qn_R(side, qc)
    # axes permute then EMF→Qn skeleton frame (fixes tip cloud lying on floor).
    tips = (np.asarray(pos_mm_5x3, dtype=np.float64).reshape(5, 3) * 1e-3) @ P.T
    tips = tips @ R_e2q.T

    R_palm: Optional[np.ndarray] = None
    wrist: np.ndarray
    if qn_pos_mm is not None and qn_names is not None:
        _j21, wrist, R_palm = qn_palm_basis(qn_pos_mm, qn_names, qc)
        if not np.isfinite(wrist).all():
            if wrist_mm is not None:
                wrist = (np.asarray(wrist_mm, dtype=np.float64).reshape(3) * 1e-3) @ P.T
            else:
                ok = np.isfinite(tips).all(axis=1)
                wrist = np.nanmean(tips[ok], axis=0) if np.any(ok) else np.zeros(3)
    else:
        if wrist_mm is None:
            ok = np.isfinite(tips).all(axis=1)
            wrist = np.nanmean(tips[ok], axis=0) if np.any(ok) else np.zeros(3)
        else:
            wrist = (np.asarray(wrist_mm, dtype=np.float64).reshape(3) * 1e-3) @ P.T
        j_syn = np.full((21, 3), np.nan, dtype=np.float64)
        j_syn[JOINT_WRIST] = wrist
        if np.isfinite(tips[2]).all():
            j_syn[JOINT_MIDDLE_MCP] = tips[2]
        if np.isfinite(tips[0]).all():
            j_syn[JOINT_THUMB_CMC] = tips[0]
        R_palm = palm_rotation_from_joints21(j_syn)

    if R_palm is None:
        R_palm = np.eye(3, dtype=np.float64)

    anat_pts = apply_palm_train_points(tips, wrist, R_palm, side, roll)

    quat_out = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1))
    if quat_wxyz_5x4 is not None:
        quat_in = np.asarray(quat_wxyz_5x4, dtype=np.float64).reshape(5, 4)
        for i in range(5):
            if not np.isfinite(quat_in[i]).all():
                continue
            R_s = _quat_wxyz_to_R(quat_in[i])
            # sensor → axes → emf_to_qn → palm train
            R_perm = R_e2q @ (P @ R_s @ P.T) @ R_e2q.T
            R_a = apply_palm_train_R(R_perm, R_palm, side, roll)
            quat_out[i] = _R_to_quat_wxyz(R_a)

    pos_ok = np.isfinite(anat_pts).all(axis=1)
    if valid_5 is None:
        valid = pos_ok
    else:
        valid = np.asarray(valid_5, dtype=bool).reshape(5) & pos_ok
    return {
        "emf_tips_m": anat_pts.astype(np.float64),
        "emf_quat_wxyz": quat_out.astype(np.float64),
        "emf_valid": valid.astype(bool),
        "emf_frame": np.asarray("aligned"),
    }


def emf_tips_to_train_wrist_right(
    pos_mm_5x3: np.ndarray,
    side: str,
    qn_compare: Optional[Mapping[str, Any]] = None,
    *,
    wrist_mm: Optional[Sequence[float]] = None,
    qn_pos_mm: Optional[np.ndarray] = None,
    qn_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Backward-compatible: positions only → ``wrist_anat_right``."""
    return emf_6dof_to_train_wrist_right(
        pos_mm_5x3,
        side,
        qn_compare,
        wrist_mm=wrist_mm,
        qn_pos_mm=qn_pos_mm,
        qn_names=qn_names,
    )["emf_tips_m"]


def prepare_hand_train_sample(
    *,
    side: str,
    nokov_t_m_26: Optional[np.ndarray] = None,
    nokov_valid_26: Optional[np.ndarray] = None,
    qn_pos_mm: Optional[np.ndarray] = None,
    qn_names: Optional[Sequence[str]] = None,
    emf_pos_mm_5x3: Optional[np.ndarray] = None,
    emf_quat_wxyz_5x4: Optional[np.ndarray] = None,
    emf_valid_5: Optional[np.ndarray] = None,
    emf_frame: str = "aligned",
    qn_compare: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build multimodal sample.

    - Nokov / Qn skeleton → ``wrist_anat_right`` (for local compare / proprio).
    - EMF: ``emf_frame="aligned"`` (default) or ``"raw"`` full 5×6DoF.

    Independent vision GT remains Nokov in **camera / crop-eye** (dataset
    elsewhere); local-frame alignment is for glove modalities + optional
    Qn↔Nokov consistency, not for replacing camera labels.
    """
    qc = load_qn_compare(qn_compare)
    mode = str(emf_frame).strip().lower()
    if mode in {"wrist", "wrist_anat_right", "anat", "aligned"}:
        mode = "aligned"
    elif mode in {"raw", "sensor", "native"}:
        mode = "raw"
    else:
        raise ValueError(f"emf_frame must be aligned|raw, got {emf_frame!r}")

    out: Dict[str, Any] = {
        "frame": TRAIN_FRAME_NAME,
        "side_src": str(side).lower(),
        "mirrored_to_right": bool(is_left_side(side)),
        "qn_compare": qc,
        "emf_frame": mode,
        "meta": train_frame_metadata(qc),
    }
    if qn_pos_mm is not None and qn_names is not None:
        out["joints21_qn_m"] = qn_to_train_wrist_right(qn_pos_mm, qn_names, side, qc).astype(
            np.float64
        )
    if emf_pos_mm_5x3 is not None:
        wrist_mm = None
        if qn_pos_mm is not None and qn_names is not None:
            n2i = {str(n): i for i, n in enumerate(qn_names)}
            wi = n2i.get("wrist")
            if wi is not None:
                wrist_mm = np.asarray(qn_pos_mm[wi], dtype=np.float64)
        if mode == "raw":
            emf = pack_emf_raw_6dof(emf_pos_mm_5x3, emf_quat_wxyz_5x4, emf_valid_5)
        else:
            emf = emf_6dof_to_train_wrist_right(
                emf_pos_mm_5x3,
                side,
                qc,
                quat_wxyz_5x4=emf_quat_wxyz_5x4,
                valid_5=emf_valid_5,
                wrist_mm=wrist_mm,
                qn_pos_mm=qn_pos_mm,
                qn_names=qn_names,
            )
        out["emf_tips_m"] = emf["emf_tips_m"]
        out["emf_quat_wxyz"] = emf["emf_quat_wxyz"]
        out["emf_valid"] = emf["emf_valid"]
    return out
