"""Fixed, label-free physical taxel atlas; no pose observations enter geometry."""

import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT / "configs/tactile_skin"
REFERENCE = PROJECT / "third_party/lingbot_touch/multires_references_v1.json"
DEFAULT_LAYOUT = PROJECT / "configs/v17/lingbot_layout.json"
GROUPS = ((0, 1, 2), (3, 4, 5), (7, 8, 9), (11, 12, 13), (15, 16), (18,))
COUNTS = (258, 117, 117, 117, 85, 89)


def load_layout(path=DEFAULT_LAYOUT):
    result = json.loads(Path(path).read_text())
    if result["schema"] != "tachin-lingbot-fullhand-layout-v1":
        raise ValueError("Unknown tactile layout")
    for side in ("left", "right"):
        row = result["sides"][side]
        if row["counts"] != list(COUNTS) or len(row["pos_xyz"]) != 783:
            raise ValueError("All 783 physical taxels are required")
        if len(set(zip(row["slot_ids"], row["rows"], row["cols"]))) != 783:
            raise ValueError("Duplicate taxel addresses")
        if not np.isfinite(row["pos_xyz"]).all():
            raise ValueError("Nonfinite tactile geometry")
    return result


def layout_digest(layout):
    return hashlib.sha256(
        json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
