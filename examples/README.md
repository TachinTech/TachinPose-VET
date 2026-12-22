# Test recordings

Try [ball handling](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_ball_handling.zip) for alternating grasps or [pen handling](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_pen_handling.zip) for a fine grip. Each recording contains 900 synchronized stereo pairs at 30 fps (30 seconds, 1600 × 1200 per camera), IMU readings, calibration, EMF observations and tactile signals for both hands.

[Watch the comparison](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/demo_preview.mp4) · [Example data terms](DATA_LICENSE.txt)

The green overlay represents the left hand and the blue overlay the right. The curves show the largest normalized signal among 783 tactile sensing elements on each hand at each frame. The values are unitless. The preview shows model predictions, with no motion-capture reference.

## Docker workstation

From the repository root, use Bash, curl, unzip and GNU coreutils on a [supported Docker host](../docs/local.md). Downloading the examples requires no GitHub account.

```bash
bash start.sh --demo
```

This downloads the ball recording (about 69 MB), prepares the model cache and starts the workstation at [127.0.0.1:8820](http://127.0.0.1:8820). Select **ball_handling**, keep **Auto** and click **Run selected**. With this input, Auto chooses World and exports a LeRobot episode to `outputs/demo/ball_handling/lerobot/`.

Use `bash start.sh --demo pen` or `bash start.sh --demo all` on first launch to get the pen recording (about 70 MB) or both. With a running demo, run `bash examples/download_examples.sh all`, then refresh the browser. The workstation lists all recordings already in `examples/data/`. Use `docker start tachinpose_vet_demo` to restart a stopped demo container.

## Python inference

After [installing the dependencies and weights](../README.md#option-b--python-inference), run these commands from the repository root. The same recordings work in all modes.

```bash
bash examples/download_examples.sh all
python infer.py --input examples/data/ball_handling --mode camera --output outputs/ball_camera
python infer.py --input examples/data/pen_handling --vision-only --output outputs/pen_vision
```

With [Basalt installed](../README.md#world-coordinates-with-basalt), try world reconstruction.

```bash
python infer.py --input examples/data/ball_handling --mode world --output outputs/ball_world
```

Camera and vision-only runs produce `CameraPose.npz`. World runs produce `WorldPose.npz`. Check `infer_meta.json` for the input mode, frame count, per-hand availability and calibration warnings. Choose a fresh output directory for each run.

## Files and checks

- `bash examples/download_examples.sh [ball|pen|all] [DIRECTORY]` defaults to ball and `examples/data/`. It verifies the archive and each extracted file against pinned SHA-256 checksums. Repeating a download verifies the existing session locally. Move a modified directory aside before downloading a fresh copy.
- For manual installation, verify the ZIP against the [release checksums](https://github.com/TachinTech/TachinPose-VET/releases/download/v1.5.1/SHA256SUMS) and extract it under `examples/data/`. The ZIP contains one session directory. See the [input guide](../docs/inputs.md) for the layout.
- Both recordings preserve the original recorder flags `serial_match=false` and `status=candidate`. Expect an `UNVERIFIED_CALIBRATION` warning. Use these examples to test the pipeline. They have no ground truth for evaluating metric accuracy.
- The [data terms](DATA_LICENSE.txt) allow downloading, running and testing these examples with TachinPose-VET. They exclude redistribution and training. The source code has a separate [Apache-2.0 license](../LICENSE).
