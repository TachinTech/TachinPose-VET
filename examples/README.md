# Test recordings

Try [sandwich preparation](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_sandwich.zip) to see two hands assemble a sandwich or [glove packing](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_packing.zip) to see a pair of gloves being packed. Each recording contains 900 synchronized stereo pairs at 30 fps (30 seconds, 1600 × 1200 per camera), IMU readings, calibration, EMF observations and tactile signals for both hands.

[Watch the comparison](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_preview.mp4) · [Example data terms](DATA_LICENSE.txt)

The preview projects 21 predicted landmarks for each hand onto the left camera view. Green shows the left hand and blue shows the right. Both recordings include signals from 783 tactile sensing elements per hand.

## Docker workstation

From the repository root, use Bash, curl, unzip and GNU coreutils on a [supported Docker host](../docs/local.md). Downloading the examples requires no GitHub account.

```bash
bash start.sh --demo
```

This downloads the sandwich preparation recording (about 70 MB), prepares the model cache and starts the workstation at [127.0.0.1:8820](http://127.0.0.1:8820). Select **sandwich**, keep **Auto** and click **Run selected**. With this input, Auto chooses World and exports a LeRobot episode to `outputs/demo/sandwich/lerobot/`.

Use `bash start.sh --demo packing` or `bash start.sh --demo all` on first launch to get the glove packing recording (about 70 MB) or both. With a running demo, run `bash examples/download_examples.sh all`, then refresh the browser. The workstation lists all recordings already in `examples/data/`. Use `docker start tachinpose_vet_demo` to restart a stopped demo container.

## Python inference

After [installing the dependencies and weights](../README.md#option-b--python-inference), run these commands from the repository root. The same recordings work in all modes.

```bash
bash examples/download_examples.sh all
python infer.py --input examples/data/sandwich --mode camera --output outputs/sandwich_camera
python infer.py --input examples/data/packing --vision-only --output outputs/packing_vision
```

With [Basalt installed](../README.md#world-coordinates-with-basalt), try world reconstruction.

```bash
python infer.py --input examples/data/sandwich --mode world --output outputs/sandwich_world
```

Camera and vision-only runs produce `CameraPose.npz`. World runs produce `WorldPose.npz`. Check `infer_meta.json` for the input mode, frame count, per-hand availability and calibration warnings. Choose a fresh output directory for each run.

## Updating an existing installation

Update the checkout with `git pull --ff-only` or download the latest [standalone launcher](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/start.sh). If the workstation is already running, run `bash examples/download_examples.sh all` from an updated checkout and refresh the browser. Previously downloaded recordings stay on disk.

## Files and checks

- `bash examples/download_examples.sh [sandwich|packing|all] [DIRECTORY]` defaults to sandwich and `examples/data/`. It verifies the archive and each extracted file against pinned SHA-256 checksums. Repeating a download verifies the existing session locally. Move a modified directory aside before downloading a fresh copy.
- For manual installation, verify the ZIP against the [release checksums](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/SHA256SUMS) and extract it under `examples/data/`. The ZIP contains one session directory. See the [input guide](../docs/inputs.md) for the layout.
- Both recordings carry the calibration flags `serial_match=false` and `status=candidate`. Expect an `UNVERIFIED_CALIBRATION` warning. Use these examples to test the pipeline. They have no ground truth for evaluating metric accuracy.
- The [data terms](DATA_LICENSE.txt) allow downloading, running and testing these examples with TachinPose-VET. They exclude redistribution and training. The source code has a separate [Apache-2.0 license](../LICENSE).
