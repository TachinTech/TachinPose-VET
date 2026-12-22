#!/usr/bin/env python3
"""Convert Basalt trajectory outputs to TUM text and NPZ for downstream pipelines."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _load_tum(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts: List[float] = []
    trans: List[List[float]] = []
    quat_xyzw: List[List[float]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts.append(float(parts[0]))
            trans.append(list(map(float, parts[1:4])))
            quat_xyzw.append(list(map(float, parts[4:8])))
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(trans, dtype=np.float64),
        np.asarray(quat_xyzw, dtype=np.float64),
    )


def _load_euroc(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts: List[float] = []
    trans: List[List[float]] = []
    quat_wxyz: List[List[float]] = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            ts.append(float(row[0]) * 1e-9)
            trans.append(list(map(float, row[1:4])))
            quat_wxyz.append(list(map(float, row[4:8])))
    quat_xyzw = [[q[1], q[2], q[3], q[0]] for q in quat_wxyz]
    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(trans, dtype=np.float64),
        np.asarray(quat_xyzw, dtype=np.float64),
    )


def _quat_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = q_xyzw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def export_npz(
    ts: np.ndarray,
    trans: np.ndarray,
    quat_xyzw: np.ndarray,
    out_npz: Path,
) -> None:
    n = len(ts)
    rot = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        rot[i] = _quat_to_rot(quat_xyzw[i])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        timestamp=ts,
        t=trans,
        q_xyzw=quat_xyzw,
        R=rot,
    )


def export_tum(ts: np.ndarray, trans: np.ndarray, quat_xyzw: np.ndarray, out_tum: Path) -> None:
    out_tum.parent.mkdir(parents=True, exist_ok=True)
    with out_tum.open("w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i in range(len(ts)):
            q = quat_xyzw[i]
            t = trans[i]
            f.write(
                f"{ts[i]:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} "
                f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Basalt trajectory to TUM + NPZ.")
    parser.add_argument(
        "--input", type=Path, required=True, help="trajectory.txt or trajectory.csv"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--format", choices=["auto", "tum", "euroc"], default="auto")
    args = parser.parse_args()

    fmt = args.format
    if fmt == "auto":
        fmt = "euroc" if args.input.suffix.lower() == ".csv" else "tum"

    if fmt == "euroc":
        ts, trans, quat = _load_euroc(args.input)
    else:
        ts, trans, quat = _load_tum(args.input)

    out_dir = args.output_dir
    export_tum(ts, trans, quat, out_dir / "trajectory_tum.txt")
    export_npz(ts, trans, quat, out_dir / "trajectory.npz")
    print(f"Exported {len(ts)} poses to {out_dir}")


if __name__ == "__main__":
    main()
