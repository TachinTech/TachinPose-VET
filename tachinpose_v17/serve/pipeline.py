"""Offline reconstruction for one synchronized session."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from . import SERVICE_VERSION

REPO = Path(__file__).resolve().parents[2]


def slam_log_tail(path):
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 4096))
        return log.read().decode("utf-8", errors="replace").strip()


def slam_threads():
    # Parallel Basalt reductions can change the estimated trajectory between runs.
    return int(os.environ.get("SLAM_THREADS", "2"))


def run_slam(session, output, calib):
    root = REPO / "TachinSLAM"
    env = os.environ.copy()
    env.update(
        SCENE_NAME=session.name,
        SCENE_DIR=str(session),
        EUROC_DIR=str(session / "euroc"),
        CALIB_JSON=str(calib),
        OUTPUT_DIR=str(output),
        COPY_IMAGES="0",
        SHOW_GUI="0",
        WORKERS=os.environ.get("PREPARE_WORKERS", "4"),
        NUM_THREADS=str(slam_threads()),
        BASALT_INSTALL_DIR=str(root / ".local"),
        USE_DOUBLE="0",
    )
    env["PATH"] = str(root / ".local/bin") + ":" + env["PATH"]
    runners = root / "scripts/basalt"
    for precision, runner, directory, log_path in (
        ("float32", "run_offline_pipeline.sh", output, output.parent / "slam.log"),
        (
            "float64",
            "run_basalt_vio.sh",
            output.with_name(f"{output.name}_fp64"),
            output.parent / "slam_fp64.log",
        ),
    ):
        with log_path.open("w") as log:
            status = subprocess.run(
                ["bash", str(runners / runner)],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        path = directory / "trajectory_tum.txt"
        if status == 0 and path.is_file() and path.stat().st_size:
            return path
        tail = slam_log_tail(log_path)
        can_retry = (
            precision == "float32"
            and status == 134
            and (
                "Assertion (numerically_valid)" in tail
                or "Numerical failure in backsubstitution" in tail
            )
        )
        if not can_retry:
            detail = "\n".join(tail.splitlines()[-8:])
            raise RuntimeError(
                f"Basalt {precision} failed (exit {status}); {log_path.name}\n{detail}"
            )
        print("[slam] Basalt float32 numerical abort; retrying in float64", flush=True)
        env.update(
            USE_DOUBLE="1",
            DATASET_DIR=env["EUROC_DIR"],
            OUTPUT_DIR=str(output.with_name(f"{output.name}_fp64")),
        )


class Runtime:
    def __init__(self):
        self.model = self.tracker = self.detector = None

    def load(self, cfg):
        if self.model is not None:
            return
        import torch
        from ..inference import load_model, HandReconstructor
        from ..detection import GloveDetector
        from ..assets import check_assets

        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
        if cfg["device"].startswith("cuda") and os.environ.get("GPU_MEMORY_FRACTION"):
            torch.cuda.set_per_process_memory_fraction(
                float(os.environ["GPU_MEMORY_FRACTION"]), cfg["device"]
            )
        hashes = check_assets()
        self.provenance = {
            "artifact_sha256": hashes["weights/model.safetensors"],
            "encoder_sha256": hashes["weights/lingbot/encoder.pt"],
        }
        self.model = load_model(REPO / "weights", device=cfg["device"])
        self.tracker = HandReconstructor(self.model, REPO / "assets/soma")
        self.detector = GloveDetector(
            REPO / "weights/glove_rtdetrv2_r18_e62.ts", device=cfg["device"]
        )

    def pose(self, session, cache, cfg):
        import torch
        from ..tracking import track_session
        from ..data import RawSession
        from ..export import prediction_arrays
        from ..rolling import rolling_predictions
        from ..smoothing import smooth_records
        from ..tactile.cache import TactileStore

        self.load(cfg)
        detector_batch = int(cfg.get("detector_batch", os.environ.get("DETECTOR_BATCH", "8")))
        tracking = track_session(session, self.detector, batch_size=detector_batch)
        vision_only = cfg.get("vision_only", False)
        use_imu = cfg.get("use_imu", True) and not vision_only
        source = RawSession(
            session,
            load_imu=use_imu,
            load_sensors=not vision_only,
            imu_calibration=session / "T_imu_cam.json" if use_imu else None,
        )
        tactile = None if vision_only else TactileStore(cache, self.model.config.lingbot_layout)
        frame_indices = {stem: index for index, stem in enumerate(source.rows)}
        batch_size = int(os.environ.get("ROLLING_BATCH", "8"))
        export_mesh = os.environ.get("EXPORT_MESH", "0") == "1"
        keep = (
            "schema",
            "units",
            "parameter_convention",
            "timestamp_ns",
            "frame_ids",
            "right_hand",
            "camera_translation",
            "joints21_camera",
            "joints25_camera",
            "T_camera_wrist",
            "soma_parameters",
        )
        if export_mesh:
            keep += ("vertices_camera", "faces")
        self.pose_processing = {
            "detection": {
                "method": tracking["tracking_schema"],
                "config": tracking["tracking_reports"][0]["config"],
                "detector": tracking["detector"],
                "batch_size_stereo_pairs": detector_batch,
                "accepted_gaps": {
                    f"cam{i}": sum(event["accepted"] for event in report["events"])
                    for i, report in enumerate(tracking["tracking_reports"])
                },
            },
            "prediction": {
                "method": "rolling_T8_last_frame",
                "batch_size": batch_size,
                "max_history_frames": 7,
                "visual_features_reused": True,
            },
            "smoothing": {},
        }
        outputs = []

        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {key: cpu(item) for key, item in value.items()}
            return value

        for side in ("left", "right"):
            input_failures = 0

            def observations():
                nonlocal input_failures
                for stem in frame_indices:
                    if side not in source.boxes.get(stem, {}):
                        continue
                    try:
                        frame = source.frame(
                            stem, side, include_gt=False, include_sensors=not vision_only
                        )
                        yield frame if vision_only else tactile.attach(frame)
                    except (ValueError, KeyError) as exc:
                        input_failures += 1
                        if input_failures <= 5:
                            print(f"[rolling] skipped {stem}/{side}: {exc}", flush=True)

            raw = []
            with torch.inference_mode():
                for row, pred in rolling_predictions(
                    observations(),
                    self.tracker,
                    device=cfg["device"],
                    batch_size=batch_size,
                    amp=cfg["amp"] == "bf16",
                    vision_only=vision_only,
                ):
                    stem = row["stem"]
                    arrays = prediction_arrays(
                        pred,
                        timestamps_ns=[int(source.rows[stem]["timestamp_ns"])],
                        frame_ids=[stem],
                    )
                    raw.append({key: cpu(arrays[key]) for key in keep})
            filtered, info = smooth_records(
                raw,
                self.tracker.predictor.geometry,
                frame_ordinals=[frame_indices[row["frame_ids"][0]] for row in raw],
                batch_size=batch_size,
                include_mesh=export_mesh,
            )
            sources = {"detected": 0, "rescued": 0, "interpolated": 0}
            for record in filtered:
                stem = record["frame_ids"][0]
                sources[source.boxes[stem][side]["bbox_source_cam0"]] += 1
                if export_mesh:
                    mesh = session.parent / "meshes"
                    mesh.mkdir(exist_ok=True)
                    torch.save(
                        {key: record[key] for key in ("vertices_camera", "faces")},
                        mesh / f"{stem}_{side}.pt",
                    )
                outputs.append(
                    {
                        key: record[key]
                        for key in (
                            "schema",
                            "timestamp_ns",
                            "right_hand",
                            "joints21_camera",
                            "joints25_camera",
                            "T_camera_wrist",
                            "soma_parameters",
                        )
                    }
                )
            self.pose_processing["smoothing"][side] = info
            self.pose_processing["detection"][side] = {
                "exported_cam0_box_sources": sources,
                "input_failures": input_failures,
            }
            print(
                f"[rolling] {side}: {len(filtered)} targets, {info['segments']} smoothing segments",
                flush=True,
            )
        return outputs, source

    def process(self, pack, work, cfg):
        from .calibration import prepare_calibration
        from .ingest import pack_to_session, is_v2_session, copy_glove_streams, require_glove_input
        from .pro_sensors import bake_pro_sensors
        from .worldpose import pack_camerapose, pack_worldpose
        from ..tactile.cache import build_session
        from ..provenance import file_sha256
        import numpy as np

        start = time.monotonic()
        vision_only = cfg["vision_only"]
        if not vision_only:
            require_glove_input(pack)
        requested = cfg["mode"]
        output_mode = "camera" if vision_only and requested == "auto" else requested
        include_imu = not vision_only or output_mode == "world"
        session = work / "session"
        session.mkdir(parents=True)
        if is_v2_session(pack):
            for name in ("cam0", "cam1"):
                shutil.copytree(pack / name, session / name)
            for p in pack.iterdir():
                if vision_only and (
                    p.suffix == ".npz" or (not include_imu and p.name in ("ego_imu.csv", "imu.csv"))
                ):
                    continue
                if p.is_file() and p.name not in ("WorldPose.npz", "infer_meta.json"):
                    shutil.copy2(p, session / p.name)
            if not vision_only:
                copy_glove_streams(pack, session)
            if not (session / "imu.csv").exists() and (session / "ego_imu.csv").is_file():
                (session / "ego_imu.csv").rename(session / "imu.csv")
        else:
            pack_to_session(pack, session, vision_only=vision_only, include_imu=include_imu)
        rows = list(csv.DictReader((session / "frames.csv").open()))
        if not rows:
            raise ValueError("No decoded stereo frames")
        stamps = [int(r["timestamp_ns"]) for r in rows]
        from .local_calibration import install_local_calibration

        mode, calibration_source = install_local_calibration(
            session, output_mode, stamps, cfg["pose_calib_dir"], cfg["basalt_calib"]
        )
        cfg["use_imu"] = not vision_only and not calibration_source["imu_missing"]
        slam_calib = None
        if mode == "world" or calibration_source["source"] == "session_files":
            slam_calib = prepare_calibration(
                session,
                session / "basalt_calib.json",
                require_exact_size=calibration_source["source"] != "session_files",
            )
        # Legacy prepared sessions may lack host column: use camera clock only
        # when it is already absolute, never guess an epoch for relative PTS.
        if not vision_only and "host_recv_us" not in rows[0]:
            if int(rows[0]["timestamp_ns"]) < 1_000_000_000_000_000_000:
                raise ValueError("Missing glove host clock mapping")
            for row in rows:
                row["host_recv_us"] = str(int(row["timestamp_ns"]) // 1000)
            with (session / "frames.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        if vision_only:
            availability, cache = {}, None
        else:
            availability = bake_pro_sensors(session, REPO / "configs/tactile_norm_stats.json")
            cache = work / "pressure"
            build_session(session, cache, REPO / "configs/v17/lingbot_layout.json")
        body = session / "T_body_rig.json"
        tum = None
        if mode == "world":
            with ThreadPoolExecutor(max_workers=1) as pool:
                slam = pool.submit(run_slam, session, work / "slam", slam_calib)
                predictions, source = self.pose(session, cache, cfg)
                tum = slam.result()
            result = pack_worldpose(
                predictions,
                stamps,
                source.camera_to_rig[0],
                json.loads(body.read_text())["T_body_rig"],
                tum,
            )
        else:
            predictions, source = self.pose(session, cache, cfg)
            result = pack_camerapose(predictions, stamps)
        if not result["valid"].any():
            raise ValueError("No valid hand predictions. Check detections and calibration.")
        result["T_cam1_cam0"] = np.linalg.solve(source.camera_to_rig[1], source.camera_to_rig[0])
        for i, (K, D) in enumerate(source.cameras):
            result[f"K_cam{i}"] = K
            result[f"D_cam{i}"] = D
            if mode == "world":
                result[f"T_cam{i}_rig"] = source.camera_to_rig[i]
        result["image_size"] = np.array(source.image_size)
        out = work / ("WorldPose.npz" if mode == "world" else "CameraPose.npz")
        np.savez_compressed(out, **result)
        # Read back the staged artifact before it can be committed to input/OSS.
        from .worldpose import validate_worldpose

        with np.load(out, allow_pickle=False) as check:
            if mode == "world":
                validate_worldpose(check)
            elif not np.isfinite(check["joints_cam0"][check["valid"]]).all():
                raise ValueError("Nonfinite camera joints")
        meta = dict(
            version=SERVICE_VERSION,
            release=os.environ.get("TACHINPOSE_VERSION", SERVICE_VERSION),
            schema="tachin-infer-meta-v1.5",
            backend="v17_lingbot_offline_t8",
            pose_mode="multi_split_parallel",
            checkpoint=self.provenance,
            units="meters",
            joints_frame=str(result["joints_frame"]),
            mode=mode,
            requested_mode=requested,
            pose_file=out.name,
            vision_only=vision_only,
            sides=["left", "right"],
            n_frames=len(rows),
            n_left=int(result["valid"][0].sum()),
            n_right=int(result["valid"][1].sum()),
            enabled_modalities={
                "vision": True,
                "EMF raw": self.model.config.use_emf and not vision_only,
                "EMF skeleton": self.model.config.use_qn and not vision_only,
                "tactile": self.model.config.use_tactile and not vision_only,
                "IMU": self.model.config.use_imu and source.imu is not None,
            },
            input_availability=availability,
            imu_present=source.imu is not None,
            slam_threads=slam_threads() if tum else 0,
            slam_valid_frames=int(result["slam_valid"].sum()) if tum else 0,
            slam_precision=None
            if not tum
            else "float64"
            if tum.parent.name == "slam_fp64"
            else "float32",
            slam_missing_policy="NaN; no extrapolation" if tum else "disabled",
            temporal_window=8,
            pose_processing=getattr(self, "pose_processing", None),
            tail_policy="repeat_last_for_encoder_only",
            precision=cfg["amp"],
            crop="hand_centered_pinhole_v2_256x256",
            image_geometry=json.loads((session / "stereo_kb4.json").read_text()).get(
                "deployment_pixel_transform"
            ),
            wrist_axes="+X thumb; +Z middle MCP; +Y Z cross X",
            soma_rotation_convention="cam0 root orientation followed by 24 SOMA local rotations",
            legacy_slam_aliases="c2w_sla means body-to-world" if tum else None,
            keys=sorted(result),
            calibration_source=calibration_source,
            calibration_sha256={
                p.name: file_sha256(p)
                for p in (
                    session / "stereo_kb4.json",
                    session / "T_cam_rig.json",
                    session / "T_imu_cam.json"
                    if mode == "world" or calibration_source["source"] == "session_files"
                    else None,
                    body if tum else None,
                    slam_calib if tum else None,
                )
                if p is not None
            },
            pose_sha256=file_sha256(out),
            elapsed_seconds=time.monotonic() - start,
        )
        if mode == "world":
            meta["worldpose_sha256"] = meta["pose_sha256"]
        (work / "infer_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta
