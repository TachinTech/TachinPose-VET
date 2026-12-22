# Third-party notices

TachinTech's original contributions are licensed under [Apache-2.0](LICENSE). The following components retain their own terms and notices.

## Source in this repository

- **[GEM-X](https://github.com/NVlabs/GEM-X/tree/4aef1452e5df171deff4f293c08e643eb450981e)** by NVIDIA and contributors. This repository includes a subset of GEM-X for hand inference. TachinTech removed unrelated body tasks, checkpoint conversion and training utilities and adapted the model constructor. See the [source license](third_party/GEM-X/LICENSE), [upstream attributions](third_party/GEM-X/ATTRIBUTIONS.md) and [OpenMDW 1.1 terms](third_party/GEM-X/LICENSES/LicenseRef-OpenMDW-1.1.txt). The upstream attribution file covers the full GEM-X distribution, including files omitted from this subset.
- **[LingBot-Touch](https://github.com/Robbyant/lingbot-touch/tree/8f4a6351d71d7514cf53b65278f984bdf6de1b21)** by Robbyant and contributors. Includes the tactile inference package and reference geometry. See its [Apache-2.0 license](third_party/lingbot_touch/LICENSE), [third-party notices](third_party/lingbot_touch/THIRD_PARTY_NOTICES.md) and [source revision](third_party/lingbot_touch/SOURCE.json).

## Downloads and external runtimes

- The [TachinPose-VET model repository](https://huggingface.co/Tachintech/TachinPose-VET) provides the hand reconstruction weights and glove detector. The hand model builds on NVIDIA EgoHand. The detector is based on [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR). See the model card and the license files shipped with the weights.
- The [LingBot-Touch-Small encoder](https://huggingface.co/robbyant/lingbot-touch-small/tree/38cca106c5a989a7bb973d20b2d65027b4b2a2b4) and [SOMA-X assets including MHR](https://huggingface.co/nvidia/SOMA-X/tree/v0.3.3) are downloaded from their original publishers. Review the [SOMA-X asset terms](https://huggingface.co/nvidia/SOMA-X/blob/v0.3.3/LICENSE) before use.
- [Basalt](https://gitlab.com/VladyslavUsenko/basalt) runs as an optional external executable for world tracking. This repository contains the integration scripts. For Python inference, install the binary, shared libraries and configuration separately.
- Python dependencies are installed separately. Their licenses apply to their respective packages.

## Local workstation image

The [Docker build](docker/Dockerfile) includes [Basalt 0.1.7](https://gitlab.com/VladyslavUsenko/basalt/-/releases/0.1.7) under the [BSD 3-Clause license](docker/licenses/Basalt.LICENSE). The [Go exporter](local/exporter/) is compiled from this repository. See the [Go license](docker/licenses/Go.LICENSE) and [linked module notices](docker/licenses/go/modules.json). These notices are installed under `/licenses` in the image.

The Debian packages, including FFmpeg, retain their package-specific licenses in `/usr/share/doc/*/copyright`. Exact installed versions can be listed with `dpkg-query -W`. Debian publishes [source packages](https://sources.debian.org/) and [versioned snapshots](https://snapshot.debian.org/). Python package metadata and notices are in `/opt/venv/lib/python3.12/site-packages/`. The [PyTorch](https://pytorch.org/) wheels and their NVIDIA CUDA runtime dependencies remain subject to their upstream licenses. Model downloads are separate from the container.
