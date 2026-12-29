# Model files

**English** · [简体中文](MODELS.zh-CN.md)　|　[Home](../README.md) · [Reproduction guide](REPRODUCING.md)

Find the checkpoint archive in [**Releases**](https://github.com/RaySmith25/RELOAD/releases/tag/v1.0.0) under the name `RELOAD-weights-v1.0.0.zip`. Extract it at the root of this repository. It creates a `checkpoints/` directory. The archived CPU analyses need no model files.

| Role | Filename in `checkpoints/` | Selected update | EMA tensors |
| --- | --- | ---: | ---: |
| Stage I base | `parallel_dflash_1block_weighted8_bf16_step180120.pt` | 180,120 | 26 |
| Main Role-LoRA | `role_lowrank8_dflash180120_effect_full8000_step007000.pt` | 7,000 | 64 |
| Strict FREE reproduction | `free_drafter_256_fullblock_tf32.pt` | 180,120 | 23 |

These three exports contain the EMA tensors, training step and minimal loading metadata. Each tensor was checked against its training checkpoint for exact value and dtype agreement. The Stage II file contains both branches. The run continued to 8,000 updates and the selected EMA is from 7,000. Use this file with the 180,120-update base. The 84,056-update comparison and follow-up Rank8 studies used separately trained adapters. Their weights are outside this release.

## Check the exports

Run from the repository root. The first command assumes the archive has been saved in the current directory. Skip extraction if the archive has already been unpacked.

```bash
python -m zipfile -e RELOAD-weights-v1.0.0.zip .
python tools/reproduce.py check --drafters
```

The launcher streams each file through SHA-256 before loading it. The [machine-readable manifest](../WEIGHTS_MANIFEST.json) lists the expected size and `sha256` of each exported file. The `training_file_sha256` fields identify the historical training files recorded in the [paper protocol](../camera_ready/protocol/checkpoints.json). Removing optimizer state and unrelated metadata changes file hashes. Verify the distributed files against the export fields.

## Obtain the official Target

Read the [DiT license](https://github.com/facebookresearch/DiT#license) first. Use the official ImageNet-256 DiT-XL/2 checkpoint. The following commands assume a fresh Target location.

```bash
mkdir -p checkpoints
curl --fail --location https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt -o checkpoints/DiT-XL-2-256x256.pt
python tools/reproduce.py check --weights
```

Expected Target SHA-256 is `9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`. The Target, VAE and ImageNet are obtained separately. The paper benchmark times latent sampling, so it does not need decoded images, a VAE or the ImageNet training set.

## Intended use and attribution

For research on speculative sampling with the paper's fixed-posterior DiT-XL/2 target chain, use [the documented benchmark](REPRODUCING.md#primary-benchmark). The released EMAs support inference and Stage II initialization. Exact optimizer resume requires full trusted training state. Latency depends on hardware, runtime and concurrent work. The measurements do not establish performance for arbitrary models or schedules.

The authors' rights in the three EMA exports are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit Xirong Wang, Haozhi Han and Ruge Zhang, identify the RELOAD checkpoint and release version, include the license link and indicate any changes. The archive carries the full terms and attribution. See the [component licenses](../THIRD_PARTY_NOTICES.md) for upstream conditions.
