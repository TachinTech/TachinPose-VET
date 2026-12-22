# TachinPose-VET

[Project website](https://tachintech.github.io/TachinPose-VET/) · [Paper](https://arxiv.org/abs/2612.04906) · [Model weights](https://huggingface.co/Tachintech/TachinPose-VET) · [Demo recordings](examples/README.md) · [Input formats](docs/inputs.md) · [Calibration example](docs/calibration.example.json) · [Licenses](THIRD_PARTY_NOTICES.md)

TachinPose-VET reconstructs both hands in 3D from synchronized egocentric stereo video. It combines image features with electromagnetic (EMF) fingertip poses, a glove skeleton and tactile signals from 783 sensing elements per hand. The output includes 21 hand landmarks, wrist transforms and SOMA-Hand parameters for each tracked hand. A vision-only mode accepts calibrated stereo video without glove or IMU recordings.

This repository contains the offline inference code for release 1.5.1. The detector was trained on sensing gloves. Accuracy on bare hands has not been established.

## Option A — Docker Web Workstation (recommended)

On Linux with an NVIDIA GPU, Docker and the NVIDIA Container Toolkit, run the following commands. The launcher downloads the model files on first use and keeps them in a local cache.

```bash
git clone https://github.com/TachinTech/TachinPose-VET.git
cd TachinPose-VET
bash start.sh --demo
```

The demo downloads the 30-second sandwich recording (about 70 MB). It requires curl, unzip and GNU coreutils. Select **sandwich** and click **Run selected**. Use `bash start.sh --demo all` for both sandwich and packing recordings, or `bash start.sh /absolute/path/to/recordings /absolute/path/to/results` for your own data. [Preview both recordings](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_preview.mp4) · [Example data terms](examples/DATA_LICENSE.txt)

Open [the workstation](http://127.0.0.1:8820) to queue recordings. Choose **Vision only** for stereo without gloves or **World** for visual-inertial tracking and LeRobot export. See the [workstation guide](docs/local.md) for inputs, GPU settings, offline use and source builds.

## Option B — Python Inference

### Install

Use Linux x86-64, Python 3.12 and an NVIDIA GPU. Start with one process on one GPU. Allow about 4.6 GB for model files, plus space for the Python environment, decoded frames and outputs. The commands below target CUDA 12.9. Check that your NVIDIA driver supports the selected [PyTorch build](https://pytorch.org/get-started/previous-versions/).

```bash
git clone https://github.com/TachinTech/TachinPose-VET.git
cd TachinPose-VET
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu129
python -m pip install 'https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl' -r requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

### Download the models

Review the [component licenses](THIRD_PARTY_NOTICES.md) before downloading. The installer uses public Hugging Face repositories and verifies SHA-256 checksums. It skips files that already match.

```bash
python download_weights.py
python download_weights.py --check
```

To test the installation with stereo video and glove signals, run the following commands. See the [example guide](examples/README.md) for vision-only and World modes. The recordings retain the device's unverified calibration warning.

```bash
bash examples/download_examples.sh sandwich
python infer.py --input examples/data/sandwich --mode camera --output outputs/sandwich_camera
```

| Source | Installed files | Local directory |
| --- | --- | --- |
| [Tachintech/TachinPose-VET](https://huggingface.co/Tachintech/TachinPose-VET) | Reconstruction model, configuration and RT-DETRv2 glove detector | `weights/` |
| [LingBot-Touch-Small](https://huggingface.co/robbyant/lingbot-touch-small/tree/38cca106c5a989a7bb973d20b2d65027b4b2a2b4) | Frozen encoder and configuration | `weights/lingbot/` |
| [NVIDIA SOMA-X v0.3.3](https://huggingface.co/nvidia/SOMA-X/tree/v0.3.3) | SOMA-Hand geometry and MHR assets | `assets/soma/` |

The model loads the same architecture in both input modes. Download all 12 files even for vision-only inference. The [revision pins](configs/weights.json) select the exact encoder used during training. Later LingBot bundles contain different weights. For offline use, copy the complete checkout with the downloaded directories to the target machine and run `python download_weights.py --check` there.

### Reconstruct one session

Pass a directory containing one unpacked recording. Each command writes to a new directory outside the input. Existing outputs are protected from overwriting.

#### Stereo video only

```text
session/
├── video_left_cam0.mp4
├── video_right_cam1.mp4
└── calibration.json
```

For synchronized, equal-length videos with the same frame rate, the two streams are paired by frame index. Otherwise provide [timestamp tables](docs/inputs.md). Replace the illustrative numbers in [calibration.example.json](docs/calibration.example.json) with the KB4 intrinsics of **each decoded video** and the relative transform from cam0 to cam1. Translation is in meters.

```bash
python infer.py --input ./session --vision-only --output ./outputs/stereo
```

#### Stereo video with glove recordings

Keep the recorder's camera timestamp tables and glove NPZ files together with the two videos. The reader accepts the [original recorder names and standardized names](docs/inputs.md). It can read the calibration embedded in `meta_data.json`. A user-supplied `calibration.json` takes precedence.

```bash
python infer.py --input ./recording --mode camera --output ./outputs/fused
```

Use `--mesh` to save camera-space meshes. The default device is `cuda:0`. For a different GPU, use `--device cuda:1` or set `CUDA_VISIBLE_DEVICES` before launching the process. Use `python infer.py --help` to list the options.

#### World coordinates with Basalt

World reconstruction also needs a synchronized IMU stream, the transform from cam0 to the IMU, and [Basalt](https://gitlab.com/VladyslavUsenko/basalt). Camera-only reconstruction skips Basalt. To install the upstream release under `~/.local`, download and review its installer, then run it.

```bash
curl -fsSL https://gitlab.com/VladyslavUsenko/basalt/-/raw/master/scripts/install.sh -o /tmp/basalt-install.sh
sh /tmp/basalt-install.sh
source SLAM/scripts/basalt/env_basalt.sh
command -v basalt_vio
test -f "$BASALT_VIO_CONFIG"
python infer.py --input ./recording --mode world --output ./outputs/world
```

A separate installation can provide `basalt_vio` on `PATH` and set `BASALT_VIO_CONFIG` to the absolute path of `euroc_config.json`. Basalt uses two threads by default. Parallel reductions may produce small differences in world trajectories between runs. Set `SLAM_THREADS=1` to reduce this variation.

| Mode | Result |
| --- | --- |
| `--mode camera` | Cam0 coordinates without visual-inertial odometry |
| `--mode world` | Camera, rig and world coordinates. Missing IMU or extrinsics cause an error. |
| `--mode auto` (default) | Glove mode uses world coordinates when the IMU and calibration are available. Vision-only mode defaults to camera coordinates. |

With `--vision-only --mode world`, the IMU is used only for camera tracking. With automatic mode and a complete IMU recording, install Basalt or choose `--mode camera` explicitly.

## Read the output

Each run writes `infer_meta.json` and either `CameraPose.npz` or `WorldPose.npz`. The metadata records calibration warnings, input availability, model checksums and detection counts. The optional `meshes/` directory contains one PyTorch file per valid hand and frame.

```python
import numpy as np

with np.load("outputs/stereo/CameraPose.npz", allow_pickle=False) as pose:
    for i, side in enumerate(pose["sides"]):
        keep = pose["valid"][i]
        time_ns = pose["timestamp_ns"][keep]
        joints_m = pose["joints_cam0"][i, keep]  # [valid frames, 21, 3]
        print(side, len(time_ns), joints_m.shape)
```

The frame axis contains every paired stereo timestamp. Hand order is left, right. Missing positions are NaN. For world landmarks, use `pose["joints_world"]` and combine `pose["valid"]` with `pose["slam_valid"][None, :]`. The legacy `joints` field in `WorldPose.npz` is in the rig frame.

## License

TachinTech releases its code under the [Apache License 2.0](LICENSE). The [example data terms](examples/DATA_LICENSE.txt) allow downloading, running and testing the recordings with TachinPose-VET. Third-party code, weights and assets retain their [respective licenses](THIRD_PARTY_NOTICES.md).
