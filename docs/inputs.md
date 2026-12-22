# Recording and calibration guide

One invocation of [infer.py](../infer.py) processes a single extracted session. Keep different takes in separate directories. Only local files are read during inference.

## Stereo input

The preferred video names are `video_left_cam0.mp4` and `video_right_cam1.mp4`. The reader also recognizes a pair of files ending in `_left.mp4` and `_right.mp4`. Provide one pair per directory. Use the original fisheye images at the resolution described by the calibration.

For vision-only mode without timestamp CSVs, the videos must have the same length and frame rate and already be synchronized. The output clock then starts at zero. For glove fusion or world tracking, include both timestamp tables in the recording. The reader tries the video stem plus `.csv` first, then `video_left_ts.csv` and `video_right_ts.csv`.

```csv
file_seq,frame_index,hw_timestamp_s,pc_timestamp_s
1,30,1700000000.000000,1700000000.023000
2,31,1700000000.033333,1700000000.056333
```

- `file_seq` is the one-based frame position in that video. `frame_index` is the recorder's frame counter.
- `hw_timestamp_s` is the camera time in seconds. The reader pairs frames within 2 ms and uses the left hardware timestamp as the output time.
- `pc_timestamp_s` is the host receive time in seconds. The left host clock aligns the glove streams with the stereo pair. Keep timestamp tables ordered.

An already decoded session can instead provide `cam0/` and `cam1/` directories of same-stem JPG or PNG files plus `frames.csv`. Use columns `stem,timestamp_ns,host_recv_us`. The stem excludes the extension. Use the host clock for `host_recv_us` in glove mode.

## Calibration

The reader selects one calibration source in the following order.

1. An explicit `calibration.json` using the [example schema](calibration.example.json).
2. The recorder's `camera.calibration.flash_candidate` in `meta_data.json`.
3. A complete legacy bundle containing `stereo_kb4.json`, `T_cam_rig.json`, `T_imu_cam.json`, `T_body_rig.json` and `basalt_calib.json`.

For camera-space reconstruction, supply the two sets of KB4 parameters and the stereo transform. Each camera needs `fx, fy, cx, cy` in pixels and `k1, k2, k3, k4` for the Kannala–Brandt distortion model. Resolution is `[width, height]` after any crop or resize. Adjust intrinsics if the image geometry has changed. A pinhole calibration with zero distortion is not equivalent to a KB4 calibration.

A transform named `T_destination_source` maps homogeneous column vectors from the source frame into the destination frame. For example, `p_cam1 = T_cam1_cam0 @ p_cam0`. Use a rigid 4×4 matrix with translation in meters and last row `[0, 0, 0, 1]`. The stereo baseline must be nonzero.

The recorder fields `serial_match=false` and `status=candidate` trigger an `UNVERIFIED_CALIBRATION` warning. Confirm the device and calibration before using these results for metric measurements.

## Glove streams

Use either naming convention below. Replace `SIDE` with `left` or `right` and `STAMP` with the recorder's timestamp suffix. A standardized filename takes precedence. Multiple matching recorder files for a single stream are ambiguous.

| Measurement | Recorder | Standardized |
| --- | --- | --- |
| Tactile signals | `SIDE_hand_data.npz` | `tactile_raw_SIDE.npz` |
| EMF fingertip poses | `emf_fingertips_SIDE_STAMP.npz` | `emf_fingertips_SIDE_raw.npz` |
| EMF skeleton | `emf_skeleton_SIDE_STAMP.npz` | `emf_skeleton_SIDE_raw.npz` |

The NPZ files use the recorder's native array layout. Keep the time dimension first. Use sorted host timestamps in seconds or provide `host_time_ns` in nanoseconds.

| Stream | Time key in seconds | Data keys |
| --- | --- | --- |
| Tactile | `timestamps` | Sensor patches named `tactile_0`, `tactile_1`, etc. See the [slot list](../tachinpose_v17/geometry/tactile_tokens.py) and [left and right layouts](../configs/tactile_skin/). |
| Fingertips | `received_timestamp_sec` | `positions_mm` of shape `[N,5,3]`, `quaternions_wxyz` or `quaternions_xyzw` of shape `[N,5,4]`, and `valid` of shape `[N,5]` |
| Skeleton | `emf_received_timestamp_sec` or `received_timestamp_sec` | `positions_local_mm` of shape `[N,J,3]` and optional `metadata_json` with `node_names`. See the [default node order](../tachinpose_v17/serve/pro_sensors.py). |

For each stereo pair, inference uses the most recent available glove sample within 100 ms. It reports missing streams in the run log and coverage in `infer_meta.json`. Zero tactile response is valid. The normalized signals are unitless. If neither hand has any aligned glove observation, fusion stops with `NO_GLOVE_INPUT`. Use `--vision-only` to bypass the glove streams explicitly.

## World tracking

Add `T_imu_cam0` to the calibration for the camera-to-IMU transform, or use a recorder bundle that contains it. Provide `ego_imu.csv` or `imu.csv` in the camera time domain with these columns in order.

```csv
timestamp_ns,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z
```

Use angular velocity in rad/s and acceleration in m/s². The stream must span the interval to reconstruct. The world frame comes from Basalt visual-inertial odometry. Missing trajectory samples remain NaN. Check `slam_valid` before using world coordinates. For custom calibration files the IMU bias corrections and camera time offset default to zero, with [recorder noise and update-rate settings](../configs/calib/rig/basalt_calib.json). Check these settings when adapting the system to another IMU.
