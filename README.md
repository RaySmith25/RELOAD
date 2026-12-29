<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<h1 align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/reload.svg#still">
    <img src="assets/reload.svg" width="100%" alt="[ICLR 2027] RELOAD — Packed Future-State Re-Encoding for Low-Latency Exact Speculative Diffusion. Four source states from one trajectory are re-encoded in parallel. Verification accepts two proposals, corrects the third and discards the fourth.">
  </picture>
</h1>

<p align="center">
  <a href="configs/reload.yaml"><img src="assets/dit.svg" alt="DiT-XL/2 · ImageNet-256"></a>
  <a href="requirements-gpu.txt"><img src="assets/pytorch.svg" alt="PyTorch 2.11"></a>
  <a href="docs/REPRODUCING.md#gpu-environment"><img src="assets/cuda.svg" alt="CUDA 12.8"></a>
</p>

<p align="center">
  <a href="docs/MODELS.md">Checkpoints</a> ·
  <a href="docs/REPRODUCING.md">Reproduction guide</a> ·
  <a href="evidence_bundle/EVIDENCE_MAP.md">Paper tables</a> ·
  <a href="CITATION.cff">Citation</a>
</p>

**RELOAD** drafts a rough diffusion trajectory, then revisits its future states in one parallel pass. On ImageNet-256, this cut mean sampling time from **6.092 to 5.482 seconds per image** compared with our strict FREE reproduction. Both methods used eight A100 GPUs.

## 🔥 News

- **December 17, 2026** · RELOAD was accepted at **ICLR 2027**.

<details>
<summary><strong>Abstract</strong></summary>

When a parallel drafter predicts an entire block from one state, later predictions cannot see how the trajectory evolves. RELOAD makes a coarse prediction first, packs the resulting source states into a batch, and re-encodes them with cached target features. The sampler rebuilds proposals using the original anchor and per-step noise. Role-LoRA adapts only the second pass with 267,264 trainable parameters. With matched Gaussian covariances and prefix-causal proposals, reflection verification preserves the target-chain distribution in exact arithmetic.

In a single-GPU ablation with eight proposals per block, re-encoding increased mean accepted length from 2.02 to 4.52. Role-LoRA raised it to 4.77. In a separate comparison at approximately matched training cost, an earlier RELOAD checkpoint reduced latency against strict FREE by 7.23% at 1,000 steps and 3.05% at 250 steps on eight dedicated GPUs.

</details>

## 🧩 How RELOAD works

1. **Draft.** Predict the next states from the current latent and cached DiT features.
2. **Re-encode.** Pack the predicted states into one batch. The second pass uses Role-LoRA to refine the proposals in parallel.
3. **Verify.** The target checks the block and accepts a prefix. At the first rejection, reflection corrects the sample and the remaining proposals are discarded.

<p align="center">
  <img src="assets/method.png" width="610" alt="The coarse drafter predicts future states. A packed refiner rebuilds four proposals. The verifier accepts two, corrects the third and discards the fourth."><br>
  <sub>The diagram illustrates four proposals. The main benchmark uses eight.</sub>
</p>

## 📊 DiT-XL/2 on ImageNet-256

| Method | Active GPUs | Seconds/image ↓ | Mean accepted length ↑ | Mean target calls ↓ |
| --- | ---: | ---: | ---: | ---: |
| Sequential Target | 1 | 12.535 | — | 1,000.00 |
| Strict FREE | 8 | 6.092 | 4.5363 | 324.51 |
| **RELOAD** | 8 | **5.482** | **4.7645** | **315.29** |

**Table 1.** On 256 paired cases, RELOAD reduced latency by **10.01%** relative to strict FREE. The ratio of mean times was **1.111×** (paired 95% CI 1.105–1.117). We used fixed-posterior DDPM-1000, CFG 1.5, batch size 1 and a draft horizon of 8. Timings exclude image decoding.

The **2.286×** speedup over sequential Target uses more active GPU time. Only rank zero ran Target while the other seven ranks waited. Full RELOAD and strict FREE also had different training costs. [Table 2 and the training estimates](docs/REPRODUCING.md#cpu-analysis) cover the early-checkpoint comparison.

## 🚀 Quick start

### Recompute Tables 1–5 on CPU

From the repository root, use Python 3.10 or later. These commands need only NumPy and the saved measurements.

```bash
python -m pip install -r evidence_bundle/requirements-analysis.txt
python tools/reproduce.py check
python camera_ready/verify.py
python evidence_bundle/verify_evidence.py
```

Look for `T1.speedup_over_FREE` in the JSON output. Its first value should be approximately `1.111221`. The evidence verifier also checks the paired intervals and selected appendix results.

### Run inference on one GPU

Set up the [Linux GPU environment](docs/REPRODUCING.md#gpu-environment). Extract `RELOAD-weights-v1.0.0.zip` from [**Releases**](https://github.com/RaySmith25/RELOAD/releases/tag/v1.0.0) at the repository root. It contains the Stage I base, Main Role-LoRA and strict FREE checkpoints. Follow the [model guide](docs/MODELS.md) to obtain the official DiT Target separately.

```bash
python tools/reproduce.py check --weights
python tools/reproduce.py smoke --devices 0 --cases 2 --output outputs/smoke.json
```

### Reproduce the eight-GPU benchmark

Use eight idle GPUs assigned to your job. Check that `outputs/main256.occupancy.json` reports `exclusive: true` before interpreting the timings.

```bash
python tools/reproduce.py benchmark --devices 0,1,2,3,4,5,6,7 --output outputs/main256.json
python tools/summarize_run.py outputs/main256.json --output outputs/main256_summary.json
```

### Train the drafters

The [training guide](docs/REPRODUCING.md#training) covers [Stage I](configs/training/stage_i.yaml), [Role-LoRA](configs/training/stage_ii.yaml) and [strict FREE](configs/training/strict_free.yaml). Stage II defaults to the released 180,120-update base. If you train your own base, change the initialization path before starting Stage II.

<details>
<summary><strong>Code and experiment records</strong></summary>

| Directory | Contents |
| --- | --- |
| [free](free/) | Drafters, packed re-encoding, sampling and verification |
| [scripts](scripts/) · [tools](tools/) | Training, distributed evaluation, launch and analysis |
| [configs](configs/) | Locked cases and training recipes |
| [camera_ready](camera_ready/) · [evidence_bundle](evidence_bundle/) | Table records, protocols and analysis scripts |
| [tests](tests/) · [validation](validation/) | Regression tests and historical validation records |

The early adapter and other supplementary weights are outside this release. Use the archived records for those comparisons. ImageNet, VAE parameters, image banks and optimizer states are also excluded.

</details>

## 🙏 Acknowledgements

We thank the [DiT](https://github.com/facebookresearch/DiT) authors for the model and pretrained Target, and the [FREE](https://arxiv.org/abs/2511.20390) authors for the baseline method. The strict FREE checkpoint is our reproduction.

## 📌 Citation

```bibtex
@inproceedings{wang2027reload,
  title     = {{RELOAD}: Packed Future-State Re-Encoding for Low-Latency Exact Speculative Diffusion},
  author    = {Wang, Xirong and Han, Haozhi and Zhang, Ruge},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

The authors' original software uses [Apache-2.0](LICENSE). The three EMA checkpoints use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). DiT retains its [upstream license](upstream/DiT-main/LICENSE.txt). See [third-party notices](THIRD_PARTY_NOTICES.md) for the scope of each license.
