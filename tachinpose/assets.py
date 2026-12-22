"""Pinned release files shared by the installer and offline runtime."""

import json
from pathlib import Path

from .provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def assets():
    for bundle in json.loads((ROOT / "configs/weights.json").read_text()):
        if "manifest" in bundle:
            manifest = json.loads((ROOT / bundle["manifest"]).read_text())
            files = {item["file"]: item["sha256"] for item in manifest["files"]}
        else:
            files = bundle["files"]
        for name, digest in files.items():
            yield bundle, name, ROOT / bundle["directory"] / name, digest


def check_assets():
    hashes = {}
    errors = []
    for _, _, path, digest in assets():
        name = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            errors.append(f"Missing {name}")
        elif file_sha256(path) != digest:
            errors.append(f"SHA-256 mismatch for {name}")
        else:
            hashes[name] = digest
    if errors:
        raise ValueError(
            "\n".join(errors + ["Run python download_weights.py to repair these files."])
        )
    return hashes
