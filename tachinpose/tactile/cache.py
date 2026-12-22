"""Small mmap pressure sidecars; existing RGB/prepared caches remain immutable."""

from collections import OrderedDict
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .layout import PROJECT, DEFAULT_LAYOUT, load_layout, layout_digest
from ..provenance import file_sha256

SCHEMA = "tachin-lingbot-pressure-v1"


def array_stat(path):
    s = Path(path).stat()
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def build_session(session, root, layout_path=DEFAULT_LAYOUT):
    session, root = Path(session).resolve(), Path(root)
    layout = load_layout(layout_path)
    digest = layout_digest(layout)
    destination = root / digest[:24] / session.name
    destination.mkdir(parents=True, exist_ok=True)
    reports = []
    stats_digest = file_sha256(PROJECT / "configs/tactile_norm_stats.json")
    for side in ("left", "right"):
        source = session / "cache/glove_bake_v17" / side / "glove_frames.npz"
        meta_path = source.with_name("meta.json")
        if not source.exists():
            raise FileNotFoundError(f"Bake observed sensors before tactile packing: {source}")
        meta = json.loads(meta_path.read_text())
        if meta.get("norm_stats_sha256") != stats_digest:
            raise ValueError(f"Baked pressure normalization mismatch: {source}")
        identity = {
            "schema": SCHEMA,
            "session": str(session),
            "side": side,
            "layout_sha256": digest,
            "source_sha256": file_sha256(source),
            "metadata_sha256": file_sha256(meta_path),
            "normalization_sha256": stats_digest,
        }
        directory = destination / side
        if (directory / "manifest.json").exists():
            old = json.loads((directory / "manifest.json").read_text())
            if old["identity"] != identity:
                raise ValueError(f"Tactile sidecar changed; choose a fresh cache root: {directory}")
            for name, info in old["files"].items():
                if array_stat(directory / name) != {k: info[k] for k in ("bytes", "mtime_ns")}:
                    raise ValueError(f"Changed pressure cache: {directory / name}")
            reports.append({**old, "reused": True})
            continue
        with np.load(source) as data:
            patches, patch_valid = data["tac_patch"], data["tac_patch_valid"]
            ids, stems, available = data["tac_slot_id"], data["stem"], data["has_tac"].astype(bool)
            atlas = layout["sides"][side]
            sensors = json.loads(
                (PROJECT / "configs/tactile_skin" / f"tactile_skin.schema.{side}.json").read_text()
            )["sensors"]
            pressure = np.zeros((len(stems), 783, 1), dtype=np.float32)
            valid = np.zeros((len(stems), 783), dtype=bool)
            above, seen = 0, 0
            slots = np.asarray(atlas["slot_ids"])
            rr, cc = np.asarray(atlas["rows"]), np.asarray(atlas["cols"])
            for slot in sorted(set(slots.tolist())):
                selected = np.flatnonzero(slots == slot)
                matches = ids == slot
                if ((matches.sum(-1) > 1) & available).any():
                    raise ValueError("Duplicate observed tactile slot within a frame")
                present = matches.any(-1) & available
                if not present.any():
                    continue
                j = matches.argmax(-1)
                sensor = sensors[str(slot)]
                width = sensor["shape"][1]
                # Bake mirrors left UV to right. Undo exactly once so raw
                # sensor addresses and the per-side atlas use the same order.
                columns = width - 1 - cc[selected] if side == "left" else cc[selected]
                values = patches[
                    np.arange(len(stems))[:, None], j[:, None], rr[selected][None], columns[None]
                ]
                mask = (
                    patch_valid[
                        np.arange(len(stems))[:, None],
                        j[:, None],
                        rr[selected][None],
                        columns[None],
                    ]
                    & present[:, None]
                    & np.isfinite(values)
                )
                above += int(((values > 1) & mask).sum())
                seen += int(mask.sum())
                pressure[:, selected, 0] = np.where(mask, np.clip(values, 0, 1), 0)
                valid[:, selected] = mask
        if len(set(stems.tolist())) != len(stems):
            raise ValueError("Duplicate camera stems in tactile cache")
        order = np.argsort(stems)
        temporary = Path(tempfile.mkdtemp(prefix=f"{side}.partial.", dir=destination))
        try:
            for name, array in [
                ("pressure.npy", pressure[order]),
                ("valid.npy", valid[order]),
                ("stems.npy", stems[order]),
            ]:
                np.save(temporary / name, array)
            report = {
                "identity": identity,
                "samples": len(stems),
                "taxels": 783,
                "upper_clip_fraction": above / max(seen, 1),
                "files": {
                    p.name: {**array_stat(p), "sha256": file_sha256(p)}
                    for p in temporary.glob("*.npy")
                },
            }
            (temporary / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(directory)
        except BaseException:
            shutil.rmtree(temporary)
            raise
        reports.append({**report, "reused": False})
    return {"session": session.name, "sides": reports}


class TactileStore:
    def __init__(self, root, layout_path=DEFAULT_LAYOUT):
        self.root = Path(root) / layout_digest(load_layout(layout_path))[:24]
        self.maps = OrderedDict()

    def manifest(self, session, side):
        path = self.root / session / side / "manifest.json"
        data = json.loads(path.read_text())
        if (
            data["identity"]["schema"] != SCHEMA
            or data["identity"]["layout_sha256"][:24] != self.root.name
        ):
            raise ValueError("Tactile cache layout mismatch")
        for name, info in data["files"].items():
            if array_stat(path.parent / name) != {k: info[k] for k in ("bytes", "mtime_ns")}:
                raise ValueError(f"Tactile cache file changed: {path.parent / name}")
        return data

    def row(self, session, side, stem):
        key = (session, side)
        if key not in self.maps:
            self.manifest(*key)
            directory = self.root / session / side
            self.maps[key] = {
                name: np.load(directory / (name + ".npy"), mmap_mode="r")
                for name in ("pressure", "valid", "stems")
            }
            if len(self.maps) > 16:
                self.maps.popitem(last=False)
        self.maps.move_to_end(key)
        arrays = self.maps[key]
        i = int(np.searchsorted(arrays["stems"], stem))
        if i == len(arrays["stems"]) or str(arrays["stems"][i]) != stem:
            # Missing sensor observations are explicit, not synthesized contacts.
            return {"values": torch.zeros(783, 1), "valid": torch.zeros(783, dtype=torch.bool)}
        return {
            "values": torch.from_numpy(arrays["pressure"][i].copy()),
            "valid": torch.from_numpy(arrays["valid"][i].copy()),
        }

    def attach(self, frame):
        return {
            **frame,
            "sensors": {
                **frame.get("sensors", {}),
                "tactile": self.row(frame["session"], frame["side"], frame["stem"]),
            },
        }

    def __getstate__(self):
        return {**self.__dict__, "maps": OrderedDict()}
