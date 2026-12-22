"""SOMA-only raw session reader; detector boxes are observations, never GT crops."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .provenance import file_sha256
from .crop_cache import NativeCropCache, normalize_rgb

CROP_EDGE_SCALE = 1.15


def read_json(path):
    return json.loads(Path(path).read_text())


def transform_np(points, T):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def calibration(session):
    stereo = read_json(Path(session) / "stereo_kb4.json")
    rig = read_json(Path(session) / "T_cam_rig.json")
    cameras = []
    for i in range(2):
        a = stereo[f"cam{i}_intrinsics"]
        K = np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1.0]])
        cameras.append((K, np.array([a[f"k{k}"] for k in range(1, 5)])))
    # Historical names T_cam*_rig actually map camera -> rig.
    camera_to_rig = [np.asarray(rig[f"T_cam{i}_rig"], dtype=np.float64) for i in range(2)]
    return cameras, camera_to_rig, tuple(stereo["resolution"]), rig


def pinhole_crop(image, K_fisheye, distortion, box_xyxy, *, right=False, padding=CROP_EDGE_SCALE):
    """Look at the detected hand before rectification to avoid off-axis stretch.

    The official GEM-X/UmeTrack-style camera rotates toward the source bbox
    center. Intrinsics, sampled pixels and R_source_crop describe that same
    virtual camera; 3D targets and exports must apply its rotation explicitly.
    """
    from gem.common.fisheye import FisheyeCamera, perspective_crop

    x0, y0, x1, y1 = map(float, box_xyxy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Detector bbox must have positive area")
    h, w = image.shape[:2]
    camera = FisheyeCamera(K_fisheye, distortion, w, h)
    box = np.array([(x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * padding])
    rgb, K, bbox, rotation = perspective_crop(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB), box, camera, 256
    )
    original_K, original_bbox = K.copy(), bbox.copy()
    y, x = np.mgrid[:256, :256]
    rays = np.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)), -1)
    pixels = camera.project(rays @ rotation.T)
    valid = np.isfinite(pixels).all(-1) & ((pixels >= 0) & (pixels < [w, h])).all(-1)
    if right:
        rgb = rgb[:, ::-1].copy()
        valid = valid[:, ::-1].copy()
        F = np.array([[-1.0, 0, 255], [0, 1, 0], [0, 0, 1]])
        K = F @ K @ np.diag([-1.0, 1, 1])
        bbox[0] = 255 - bbox[0]
    return {
        "img": normalize_rgb(rgb),
        "rgb_uint8": rgb,
        "bbox": torch.tensor(bbox, dtype=torch.float32),
        "K": torch.tensor(K, dtype=torch.float32),
        "original_bbox": torch.tensor(original_bbox, dtype=torch.float32),
        "original_K": torch.tensor(original_K, dtype=torch.float32),
        "image_size": torch.tensor([256, 256], dtype=torch.float32),
        "source_image_size": torch.tensor([w, h], dtype=torch.float32),
        "pinhole_pixel_offset": torch.zeros(2),
        "R_source_crop": torch.tensor(rotation, dtype=torch.float32),
        "patch_valid": torch.tensor(valid.reshape(16, 16, 16, 16).mean((1, 3)) > 0.5),
    }


class RawSession:
    def __init__(
        self,
        root,
        *,
        imu_calibration="configs/calib/T_imu_cam.json",
        load_sensors=True,
        load_detections=True,
        load_imu=True,
    ):
        self.root = Path(root)
        self.rows = {row["stem"]: row for row in csv.DictReader((self.root / "frames.csv").open())}
        self.capture_origin_ns = min(int(row["timestamp_ns"]) for row in self.rows.values())
        self.cameras, self.camera_to_rig, self.image_size, self.rig_meta = calibration(root)
        self.tactile_stats_sha256 = file_sha256(
            Path(__file__).resolve().parents[1] / "configs/tactile_norm_stats.json"
        )
        if "T_imu_cam0" not in self.rig_meta and imu_calibration is not None:
            imu_path = Path(imu_calibration)
            if not imu_path.is_absolute() and not imu_path.exists():
                imu_path = Path(__file__).resolve().parents[1] / imu_path
            extra = read_json(imu_path)
            self.rig_meta["T_imu_cam0"] = extra["T_imu_cam0"]
            self.rig_meta["imu_calibration_source"] = str(imu_calibration)
        native_boxes = self.root / "cache/v17_detections.json"
        detector = None
        if not load_detections:
            self.boxes, self.detection_source = {}, None
        elif native_boxes.exists():
            detected = read_json(native_boxes)
            if detected.get("gt_filter") is not False:
                raise ValueError("V17 detections must not use GT-based filtering")
            self.boxes = detected["frames"]
            self.detection_source = str(native_boxes)
            detector = detected.get("detector")
        else:
            raise FileNotFoundError(
                f"Missing stereo detections for {self.root}"
            )
        crop_policy = {
            "frame_adapter_sha256": file_sha256(__file__),
            "cache_adapter_sha256": file_sha256(Path(__file__).with_name("crop_cache.py")),
            "stereo_sha256": file_sha256(self.root / "stereo_kb4.json"),
            "crop_edge_scale": CROP_EDGE_SCALE,
            "sampling": "hand_centered_pinhole_from_raw_KB4_v2",
        }
        if detector is not None:
            crop_policy["detector"] = detector
        self.crop_cache = NativeCropCache(self.root, crop_policy)
        self.gloves = {}
        for side in ("left", "right"):
            cache = (
                "glove_bake_v17"
                if (self.root / "cache" / "glove_bake_v17").exists()
                else "glove_bake"
            )
            path = self.root / "cache" / cache / side / "glove_frames.npz"
            if path.exists() and load_sensors:
                # NpzFile[key] decompresses the complete sequence on every
                # access. Materialize only the small numeric inputs once.
                with np.load(path) as source:
                    data = {
                        key: source[key]
                        for key in (
                            "stem",
                            "joints21_qn_m",
                            "has_qn",
                            "emf_quat_wxyz",
                            "emf_tips_m",
                            "emf_valid",
                            "tac_feat",
                            "tac_patch_valid",
                            "tac_slot_id",
                        )
                    }
                meta = read_json(path.with_name("meta.json"))
                self.gloves[side] = (data, {str(s): i for i, s in enumerate(data["stem"])}, meta)
        self.imu = None
        if load_imu and (self.root / "imu.csv").exists() and load_sensors:
            columns = np.loadtxt(
                self.root / "imu.csv", delimiter=",", skiprows=1, ndmin=2, dtype=str
            )
            stamps = columns[:, 0].astype(np.int64)
            if not (np.diff(stamps) >= 0).all():
                raise ValueError("IMU timestamps must be sorted")
            self.imu = (stamps, columns[:, 1:7].astype(np.float32))

    def frame(self, stem, side, *, include_gt=None, include_sensors=True):
        if include_gt:
            raise ValueError("Inference only")
        box = self.boxes[stem][side]
        rows = []
        for i, (K, d) in enumerate(self.cameras):
            if not box.get("view_valid", [True, True])[i]:
                K = K.copy()
                K[0, 0] = K[1, 1] = max(K[0, 0], K[1, 1])
                bbox = np.array([self.image_size[0] / 2, self.image_size[1] / 2, 256.0])
                original_K, original_bbox = K.copy(), bbox.copy()
                if side == "right":
                    F = np.array([[-1.0, 0, self.image_size[0] - 1], [0, 1, 0], [0, 0, 1]])
                    K = F @ K @ np.diag([-1.0, 1, 1])
                    bbox[0] = self.image_size[0] - 1 - bbox[0]
                rows.append(
                    {
                        "img": torch.zeros(3, 256, 256),
                        "K": torch.tensor(K, dtype=torch.float32),
                        "bbox": torch.tensor(bbox, dtype=torch.float32),
                        "original_K": torch.tensor(original_K, dtype=torch.float32),
                        "original_bbox": torch.tensor(original_bbox, dtype=torch.float32),
                        "image_size": torch.tensor(self.image_size, dtype=torch.float32),
                        "source_image_size": torch.tensor(self.image_size, dtype=torch.float32),
                        "pinhole_pixel_offset": torch.zeros(2),
                        "patch_valid": torch.zeros(16, 16, dtype=torch.bool),
                        "R_source_crop": torch.eye(3),
                    }
                )
                continue
            raw = self.root / f"cam{i}" / f"{stem}.jpg"
            if not raw.exists():
                raw = raw.with_suffix(".png")

            def build_crop():
                image = cv2.imread(str(raw))
                if image is None:
                    raise FileNotFoundError(raw)
                if image.shape[:2] != (self.image_size[1], self.image_size[0]):
                    raise ValueError("Source image dimensions disagree with camera calibration")
                return pinhole_crop(image, K, d, box[f"bbox_cam{i}"], right=side == "right")

            rows.append(self.crop_cache.get(raw, i, side, stem, box[f"bbox_cam{i}"], build_crop))
        crop_cameras = np.repeat(np.eye(4)[None], 2, axis=0)
        crop_cameras[:, :3, :3] = np.stack([r["R_source_crop"].numpy() for r in rows])
        common = np.stack(
            [
                np.linalg.solve(crop_cameras[0], np.linalg.solve(self.camera_to_rig[0], t) @ c)
                for t, c in zip(self.camera_to_rig, crop_cameras)
            ]
        )
        if side == "right":
            reflection = np.diag([-1.0, 1, 1, 1])
            common = reflection @ common @ reflection
        capture = int(self.rows[stem]["timestamp_ns"])
        origin = self.capture_origin_ns
        result = {
            "images": torch.stack([r["img"] for r in rows]),
            "K_views": torch.stack([r["K"] for r in rows]),
            "bbox_views": torch.stack([r["bbox"] for r in rows]),
            "patch_valid": torch.stack([r["patch_valid"] for r in rows]),
            "view_valid": torch.tensor(box.get("view_valid", [True, True]), dtype=torch.bool),
            "T_common_camera": torch.tensor(common, dtype=torch.float32),
            "time_seconds": torch.tensor((capture - origin) * 1e-9, dtype=torch.float64),
            "img_size": rows[0]["image_size"],
            "source_img_size": rows[0]["source_image_size"],
            "pinhole_pixel_offset": rows[0]["pinhole_pixel_offset"],
            "right_hand": torch.tensor(side == "right"),
            "R_source_crop": rows[0]["R_source_crop"],
            "R_source_crop_views": torch.stack([r["R_source_crop"] for r in rows]),
            "original_K_fullimg": rows[0]["original_K"],
            "original_bbx_xys": rows[0]["original_bbox"],
            "stem": stem,
            "side": side,
            "session": self.root.name,
            "sensors": {},
        }
        if include_sensors:
            host = int(self.rows[stem]["host_recv_us"]) * 1000
            result["sensors"] = self.sensor_frame(
                stem, side, host, rotation_source_crop=crop_cameras[0, :3, :3]
            )
        return result

    def sensor_frame(self, stem, side, host, *, rotation_source_crop=None):
        rows = {}
        if side in self.gloves:
            data, index, meta = self.gloves[side]
            if stem in index:
                if not meta.get("causal_sensors", False):
                    raise ValueError(
                        "Sensor cache uses nearest samples; rebuild with --cache-subdir glove_bake_v17 --causal-sensors"
                    )
                if meta.get("norm_stats_sha256") != self.tactile_stats_sha256:
                    raise ValueError(
                        "Sensor normalization differs from the fixed training statistics; rebuild the V17 sensor cache"
                    )
                j = index[stem]
                # Cached Qn/EMF already live in canonical anatomical-right axes.
                # Reflect anatomical Y into canonical anatomical-left, independently
                # of RGB chirality. No mocap orientation enters network inputs.
                reflect = np.diag([1.0, -1.0, 1.0])
                qn = data["joints21_qn_m"][j] @ reflect
                rows["qn"] = {
                    "values": torch.tensor(qn, dtype=torch.float32),
                    "valid": torch.full((21,), bool(data["has_qn"][j])),
                }
                quat = data["emf_quat_wxyz"][j]
                quat_valid = np.isfinite(quat).all(-1) & (np.linalg.norm(quat, axis=-1) > 1e-6)
                quat = np.where(quat_valid[:, None], quat, np.array([1.0, 0, 0, 0]))
                rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
                rot = reflect @ rot @ reflect
                rotation6d = rot[..., :2].transpose(0, 2, 1).reshape(5, 6)
                emf = np.concatenate((data["emf_tips_m"][j] @ reflect, rotation6d), -1)
                rows["emf"] = {
                    "values": torch.tensor(emf, dtype=torch.float32),
                    "valid": torch.tensor(data["emf_valid"][j] & quat_valid).bool(),
                }
                rows["tactile"] = {
                    "values": torch.tensor(data["tac_feat"][j], dtype=torch.float32),
                    "valid": torch.tensor(data["tac_patch_valid"][j].any(axis=(1, 2))),
                    "slot_ids": torch.tensor(data["tac_slot_id"][j], dtype=torch.long),
                }
        if self.imu is not None:
            # Device IMU timestamps share camera PTS, unlike glove host timestamps.
            timestamp = int(self.rows[stem]["timestamp_ns"])
            stamps, samples = self.imu
            end = int(np.searchsorted(stamps, timestamp, side="right"))
            start = max(
                int(np.searchsorted(stamps, timestamp - 100_000_000, side="right")), end - 64
            )
            selected = samples[start:end]
            values = np.zeros((64, 7), np.float32)
            valid = np.zeros(64, bool)
            if len(selected):
                gyro, accel = selected[:, :3], selected[:, 3:6]
                if "T_imu_cam0" not in self.rig_meta:
                    raise ValueError("IMU present but T_imu_cam0 calibration missing")
                # Stored T_imu_cam0 maps cam0 -> IMU; invert its rotation.
                rotation = np.asarray(self.rig_meta["T_imu_cam0"])[:3, :3].T
                gyro, accel = gyro @ rotation.T, accel @ rotation.T
                if rotation_source_crop is not None:
                    gyro, accel = gyro @ rotation_source_crop, accel @ rotation_source_crop
                if side == "right":
                    gyro *= [1, -1, -1]
                    accel *= [-1, 1, 1]
                values[-len(selected) :] = np.c_[
                    gyro, accel, (stamps[start:end] - timestamp) * 1e-9
                ]
                valid[-len(selected) :] = True
            rows["imu"] = {"values": torch.tensor(values), "valid": torch.tensor(valid)}
        return rows
