"""Release 1.5: complete stereo frame axis, rig compatibility + native SOMA."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def pack_camerapose(predictions, stamps):
    stamps = np.asarray(stamps, np.int64)
    if not len(stamps) or not (np.diff(stamps) > 0).all():
        raise ValueError("Stereo timestamps must be nonempty and strictly increasing")
    index = {int(t): i for i, t in enumerate(stamps)}
    n = len(stamps)
    result = dict(
        schema=np.array("tachin-camerapose-soma-v1"),
        units=np.array("meters"),
        timestamp_ns=stamps,
        timestamps_ns=stamps,
        sides=np.array(["left", "right"]),
        joints_frame=np.array("cam0"),
        valid=np.zeros((2, n), bool),
    )
    shapes = {
        "joints_cam0": (21, 3),
        "joints25_cam0": (25, 3),
        "T_cam0_wrist": (4, 4),
        "soma_local_rotations": (25, 3, 3),
        "soma_identity": (5,),
        "soma_scale": (27,),
    }
    for k, shape in shapes.items():
        result[k] = np.full((2, n, *shape), np.nan, np.float32)
    for row in predictions:
        if row["schema"] != "tachin-soma-prediction-v1":
            raise ValueError("Unexpected prediction schema")
        for j, t in enumerate(row["timestamp_ns"]):
            i = index[int(t)]
            s = int(row["right_hand"][j])
            if result["valid"][s, i]:
                raise ValueError("Duplicate hand/timestamp")
            for dst, src in [
                ("joints_cam0", "joints21_camera"),
                ("joints25_cam0", "joints25_camera"),
                ("T_cam0_wrist", "T_camera_wrist"),
            ]:
                result[dst][s, i] = np.asarray(row[src][j])
            params = row["soma_parameters"]
            result["soma_local_rotations"][s, i] = np.concatenate(
                [params["wrist_orient"][j], params["hand_pose"][j]], axis=0
            )
            result["soma_identity"][s, i] = params["identity_coeffs"][j]
            result["soma_scale"][s, i] = params["scale_params"][j]
            if not all(np.isfinite(result[k][s, i]).all() for k in shapes):
                raise ValueError("Nonfinite predicted hand parameters")
            result["valid"][s, i] = True
    return result


def pack_worldpose(predictions, stamps, camera_to_rig, T_body_rig, tum_path):
    result = pack_camerapose(predictions, stamps)
    result.update(schema=np.array("tachin-worldpose-soma-v1.5"), joints_frame=np.array("rig"))
    stamps = result["timestamp_ns"]
    n = len(stamps)
    A = np.asarray(camera_to_rig, np.float64)
    B = np.asarray(T_body_rig, np.float64)
    rows = np.loadtxt(tum_path, comments="#", ndmin=2)
    if (
        rows.shape[1] != 8
        or len(rows) < 2
        or not np.isfinite(rows).all()
        or not (np.diff(rows[:, 0]) > 0).all()
    ):
        raise ValueError("SLAM needs >=2 finite, increasing TUM poses")
    # Relative double times, preserving camera int64 nanoseconds throughout.
    origin_ns = round(rows[0, 0] * 1e9)
    ts = rows[:, 0] - origin_ns * 1e-9
    q = (stamps - origin_ns) * 1e-9
    coverage = (q >= ts[0] - 1e-6) & (q <= ts[-1] + 1e-6)
    # Basalt initialization often leaves leading image frames without VIO.
    # Keep the image axis; missing world poses are NaN with an explicit mask.
    transform = np.full((n, 4, 4), np.nan, np.float64)
    qq = np.clip(q[coverage], ts[0], ts[-1])
    transform[coverage] = np.eye(4)
    transform[coverage, :3, :3] = Slerp(ts, Rotation.from_quat(rows[:, 4:8]))(qq).as_matrix()
    for axis in range(3):
        transform[coverage, axis, 3] = np.interp(qq, ts, rows[:, axis + 1])
    result.update(
        T_world_body=transform,
        slam_valid=coverage,
        T_body_rig=B,
        T_cam0_rig=A,
        T_rig_from_cam0=A,
    )
    result["joints_rig"] = np.einsum("ij,stkj->stki", A[:3, :3], result["joints_cam0"]) + A[:3, 3]
    result["T_rig_wrist"] = A @ result["T_cam0_wrist"]
    worldrig = transform @ B
    result["T_world_cam0"] = worldrig @ A
    result["joints_world"] = (
        np.einsum("tij,stkj->stki", worldrig[:, :3, :3], result["joints_rig"])
        + worldrig[None, :, None, :3, 3]
    )
    result["T_world_wrist"] = worldrig[None] @ result["T_rig_wrist"]
    quat = np.full((n, 4), np.nan, np.float64)
    quat[coverage] = Rotation.from_matrix(transform[coverage, :3, :3]).as_quat()
    result["slam_traj"] = np.concatenate([transform[:, :3, 3], quat], axis=1)
    result["R_c2w_sla"] = transform[:, :3, :3]
    result["t_c2w_sla"] = transform[:, :3, 3]
    result["R_w2c_sla"] = transform[:, :3, :3].transpose(0, 2, 1)
    result["t_w2c_sla"] = -np.einsum("tij,tj->ti", result["R_w2c_sla"], transform[:, :3, 3])
    result["joints"] = result["joints_rig"]
    result["wrist_xf"] = result["T_rig_wrist"]
    validate_worldpose(result)
    return result


def validate_worldpose(r):
    n = len(r["timestamp_ns"])
    assert r["timestamp_ns"].dtype == np.int64 and r["valid"].shape == (2, n)
    assert r["joints"].shape == (2, n, 21, 3) and str(r["joints_frame"]) == "rig"
    assert r["wrist_xf"].shape == (2, n, 4, 4) and "rotmats" not in r
    if not np.isfinite(r["joints"][r["valid"]]).all():
        raise ValueError("Nonfinite valid joints")
    if not np.isnan(r["joints"][~r["valid"]]).all():
        raise ValueError("Missing hands must be NaN")
