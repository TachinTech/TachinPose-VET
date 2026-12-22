# TachinPose-VET Local

Run the browser workstation on the computer that holds your recordings. The workstation uses the same [inference entry point](../infer.py) and [pinned model files](../configs/weights.json) as Python inference. It adds a persistent job queue, local logs, GPU concurrency controls and LeRobot export.

## Quick start

Use Linux x86-64 with Docker Engine, an NVIDIA GPU, a compatible driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Both `nvidia-smi` and `docker info` should work as your current user. No host Python, CUDA toolkit, Go installation or Compose plugin is needed for the launcher.

```bash
git clone https://github.com/TachinTech/TachinPose-VET.git
cd TachinPose-VET
bash start.sh /absolute/path/to/recordings /absolute/path/to/results 8820
```

Open [http://127.0.0.1:8820](http://127.0.0.1:8820). Browse the input directory, select an inference mode, check one or more recordings and click **Run selected**. The **Job queue** shows progress and provides a log for each recording. You can close the browser while jobs run.

The launcher uses `ghcr.io/tachintech/tachinpose-vet:1.5.1`. If the default image cannot be pulled, a full source checkout can build it locally. The first run downloads about 4.6 GB of [model assets](../THIRD_PARTY_NOTICES.md) in addition to the image. Allow extra space for decoded frames, intermediate files and exported episodes.

## Try the demo recordings

Use `bash start.sh --demo` from the repository root or with the standalone [release launcher](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/start.sh). The launcher downloads the verified helper if needed. Install curl, unzip and GNU coreutils first. The first launch adds the sandwich preparation recording. Use `bash start.sh --demo packing` for the glove packing recording, or `bash start.sh --demo all 8820` for both. Choose a free port if another workstation is running.

Open the workstation, select a recording and click **Run selected**. Auto uses World on both examples. The demo uses container `tachinpose_vet_demo`, queue `~/.local/state/tachinpose-vet-demo`, inputs `examples/data/` and outputs `outputs/demo/` relative to the launcher. Run `docker start tachinpose_vet_demo` to restart it. With an existing demo, use `bash examples/download_examples.sh all` and refresh the browser to add the other recording.

Both clips have unverified recorder calibration. See the [example guide](https://github.com/TachinTech/TachinPose-VET/blob/main/examples/README.md) for expected outputs, checksums and [data terms](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/DATA_LICENSE.txt).

## Choose a mode

| UI selection | Required recording | Output below each session |
| --- | --- | --- |
| Vision only | Synchronized stereo videos and calibration | `vision/CameraPose.npz` |
| Camera | Stereo, both camera timestamp tables and glove streams | `camera/CameraPose.npz` |
| World | Camera inputs plus a time-aligned IMU stream and camera-to-IMU transform | `lerobot/meta/WorldPose.npz` and a LeRobot episode |
| Auto | Glove recording with camera inputs | World when IMU coverage and calibration allow it, otherwise camera |

Select **Vision only** explicitly for stereo recordings without gloves. For glove modes, the workstation expects tactile, EMF fingertip and EMF skeleton files for both hands. See [recording formats](inputs.md) and the [KB4 example](calibration.example.json). Recordings must be unpacked. Use one directory per session.

The output mirrors the input directory tree. Camera modes also write `infer_meta.json` and `local_job.json`. World mode includes Parquet data, videos, calibration metadata, original sensor files and `meta/stereo_pairs.csv`. Treat the export as sensitive if the recording contains identifying information. Check the calibration warnings and validity masks before using poses. Existing outputs are protected. To rerun a recording, choose another output root.

## Storage and GPU settings

Use four separate, non-overlapping directory trees. The service binds only to the loopback interface. It has no user authentication, so keep it on a trusted machine.

| Setting | Default | Purpose |
| --- | --- | --- |
| First argument | Required | Input recordings mounted read-only |
| Second argument | Required | Results directory |
| Third argument | `8820` | Loopback port |
| `TACHIN_LOCAL_CACHE` | `~/.cache/tachinpose-vet` | Verified weights under `weights/` and geometry under `soma/` |
| `TACHIN_LOCAL_WORK` | `~/.local/state/tachinpose-vet` | Queue database, logs and temporary files |
| `TACHIN_LOCAL_GPU` | `0` | One physical GPU index |
| `TACHIN_LOCAL_WORKERS` | `1` | Initial concurrency of a new queue |
| `TACHIN_LOCAL_CONTAINER` | `tachinpose_vet_local` | Docker container name |
| `TACHIN_LOCAL_IMAGE` | Versioned GHCR image | Explicit image name or digest |
| `EXPORT_MESH` | `0` | Set to `1` to export meshes |

Start with one job, especially on shared GPUs. On a dedicated 24 GB GPU, try two jobs. The launcher limits concurrency to one below 22,000 MiB, two from 22,000 MiB and four from 44,000 MiB. This is a memory-based estimate. The queue remembers changes made in the browser. Use a separate work directory for each workstation.

```bash
TACHIN_LOCAL_GPU=0 TACHIN_LOCAL_WORKERS=2 bash start.sh /data/input /data/output
docker logs --tail 50 tachinpose_vet_local
docker stop tachinpose_vet_local
docker start tachinpose_vet_local
```

To change mounts or the image, finish active jobs, stop the container, run `docker rm tachinpose_vet_local` and run the launcher again. The host directories persist. Interrupted jobs can be resubmitted.

## Build from source

```bash
docker build -f docker/Dockerfile -t tachinpose-vet:local .
TACHIN_LOCAL_IMAGE=tachinpose-vet:local bash start.sh /data/input /data/output
```

The [Dockerfile](../docker/Dockerfile) builds the [Go exporter](../local/exporter/) from source and verifies the Basalt 0.1.7 archive. No internal base image, prebuilt TachinTech executable or model checkpoint is required. The downloader has write access to the cache alone. The workstation verifies the files again, mounts the cache read-only and uses offline model loading. The image and a complete cache can be transferred to an offline machine with `docker save`, `docker load` and a copy of the cache directory. To repair damaged files, rerun the launcher with network access.

## Optional Docker Compose

Use Compose v2 with GPU support. Create writable directories before starting Compose and use the same non-overlapping paths as the launcher.

```bash
export LOCAL_UID=$(id -u) LOCAL_GID=$(id -g)
export TACHIN_INPUT=/data/input TACHIN_OUTPUT=/data/output
export TACHIN_LOCAL_WORK="$HOME/.local/state/tachinpose-vet"
export TACHIN_LOCAL_CACHE="$HOME/.cache/tachinpose-vet"
mkdir -p "$TACHIN_OUTPUT" "$TACHIN_LOCAL_WORK" "$TACHIN_LOCAL_CACHE"
docker compose -f docker/compose.yaml up -d
docker compose -f docker/compose.yaml logs -f workstation
docker compose -f docker/compose.yaml down
```

Compose defaults to one worker on GPU 0. Set `TACHIN_LOCAL_MAX_WORKERS` and `TACHIN_LOCAL_WORKERS` explicitly if the GPU can handle more concurrent jobs. Do not run Compose and the launcher against the same work directory concurrently.
