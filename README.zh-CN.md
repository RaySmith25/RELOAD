<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<h1 align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/reload.svg#still">
    <img src="assets/reload.svg" width="100%" alt="[ICLR 2027] RELOAD — 面向低延迟精确投机扩散的未来状态打包重编码。同一轨迹的四个源状态并行重编码。验证时接受前两个候选，校正第三个，丢弃第四个。">
  </picture>
</h1>

<p align="center">
  <a href="configs/reload.yaml"><img src="assets/dit.svg" alt="DiT-XL/2 · ImageNet-256"></a>
  <a href="requirements-gpu.txt"><img src="assets/pytorch.svg" alt="PyTorch 2.11"></a>
  <a href="docs/REPRODUCING.zh-CN.md#gpu-环境"><img src="assets/cuda.svg" alt="CUDA 12.8"></a>
</p>

<p align="center">
  <a href="docs/MODELS.zh-CN.md">模型权重</a> ·
  <a href="docs/REPRODUCING.zh-CN.md">复现指南</a> ·
  <a href="evidence_bundle/EVIDENCE_MAP.md">论文表格索引</a> ·
  <a href="CITATION.cff">引用信息</a>
</p>

**RELOAD** 先粗略预测扩散轨迹，再把未来各步的状态打包，一次并行完成重编码。在 ImageNet-256 上，两种方法都使用 8 张 A100。我们复现的严格版 FREE 平均每张图采样耗时 **6.092 秒**，RELOAD 将其缩短到 **5.482 秒**。

## 🔥 项目动态

- **2026 年 12 月 17 日** · RELOAD 被 **ICLR 2027** 接收。

<details>
<summary><strong>论文摘要</strong></summary>

并行草拟器从同一个起始状态预测多个扩散步，越往后的预测越缺少轨迹演化过程中的状态信息。RELOAD 先生成一条粗略轨迹，再将各步的输入状态打包，结合缓存的目标模型特征完成重编码。采样器沿用相同的起始状态和各步噪声重建候选。Role-LoRA 只适配第二遍计算，新增 267,264 个可训练参数。在高斯协方差匹配、候选生成满足前缀因果性的条件下，反射验证能在精确算术下保持目标链的分布。

在每轮草拟 8 步的单卡消融实验中，重编码将平均接受长度从 2.02 提高至 4.52，加入 Role-LoRA 后进一步提高至 4.77。另一组实验按估算的训练成本近似匹配预算。在 8 张独占 GPU 上，早期 RELOAD 检查点相较严格版 FREE 的采样延迟在 1,000 步和 250 步下分别降低了 7.23% 和 3.05%。

</details>

## 🧩 方法原理

1. **粗略草拟。** 根据当前潜变量和缓存的 DiT 特征，预测后续几个扩散步的状态。
2. **打包重编码。** 将预测状态组成一个批次，第二遍计算通过 Role-LoRA 并行细化候选。
3. **并行验证。** 目标模型检查整组候选，接受从头开始连续通过验证的部分。遇到第一个被拒绝的候选时，通过反射校正当前样本，并丢弃后续候选。

<p align="center">
  <img src="assets/method.png" width="610" alt="粗草拟器预测未来状态，重编码后生成四个候选。验证器接受前两个，校正第三个并丢弃第四个。"><br>
  <sub>图中以 4 个候选为例，主实验每轮草拟 8 个候选。</sub>
</p>

## 📊 DiT-XL/2 在 ImageNet-256 上的表现

| 方法 | 活跃 GPU 数 | 秒/图 ↓ | 平均接受长度 ↑ | 平均目标模型调用次数 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 顺序采样 Target | 1 | 12.535 | — | 1,000.00 |
| 严格版 FREE | 8 | 6.092 | 4.5363 | 324.51 |
| **RELOAD** | 8 | **5.482** | **4.7645** | **315.29** |

**论文表 1。** 在 256 个配对样例上，RELOAD 相较严格版 FREE 的平均延迟降低 **10.01%**。按两者平均耗时计算，加速比为 **1.111×**，配对 95% 置信区间为 [1.105, 1.117]。实验采用固定后验方差的 DDPM-1000，CFG 为 1.5，批量大小为 1，草拟长度为 8。计时不含图像解码。

相较顺序采样 Target，RELOAD 的加速比为 **2.286×**，同时消耗了更多活跃 GPU 秒。顺序采样只有 0 号进程执行目标模型，其余七个进程等待。完整训练的 RELOAD 与严格版 FREE 所用训练预算也不同，详见[表 2 的早期检查点对照与训练成本估算](docs/REPRODUCING.zh-CN.md#cpu-统计复算)。

## 🚀 快速开始

### 在 CPU 上复算表 1–5

在仓库根目录使用 Python 3.10 或更高版本运行以下命令。只需 NumPy 和仓库中已有的实验记录，无需下载模型权重。

```bash
python -m pip install -r evidence_bundle/requirements-analysis.txt
python tools/reproduce.py check
python camera_ready/verify.py
python evidence_bundle/verify_evidence.py
```

在输出的 JSON 中找到 `T1.speedup_over_FREE`，第一个值应约为 `1.111221`。最后一条命令还会核对配对置信区间和部分附录结果。

### 在单张 GPU 上试运行

先配置 [Linux GPU 环境](docs/REPRODUCING.zh-CN.md#gpu-环境)。从 [**Releases**](https://github.com/RaySmith25/RELOAD/releases/tag/v1.0.0) 获取 `RELOAD-weights-v1.0.0.zip`，解压到仓库根目录。压缩包包含 Stage I 基础模型、主实验 Role-LoRA 和严格版 FREE 三份权重。官方 DiT 目标模型需要按[权重指南](docs/MODELS.zh-CN.md)另行获取。

```bash
python tools/reproduce.py check --weights
python tools/reproduce.py smoke --devices 0 --cases 2 --output outputs/smoke.json
```

### 复现八卡主实验

使用已分配给当前任务的 8 张空闲 GPU。解读计时结果前，检查 `outputs/main256.occupancy.json` 中的 `exclusive` 是否为 `true`。

```bash
python tools/reproduce.py benchmark --devices 0,1,2,3,4,5,6,7 --output outputs/main256.json
python tools/summarize_run.py outputs/main256.json --output outputs/main256_summary.json
```

### 训练草拟器

[训练指南](docs/REPRODUCING.zh-CN.md#训练)包含 [Stage I](configs/training/stage_i.yaml)、[Role-LoRA](configs/training/stage_ii.yaml) 和[严格版 FREE](configs/training/strict_free.yaml) 的训练方法。Stage II 默认从发布的 180,120 步基础模型初始化。若使用自己训练的基础模型，请先修改初始化路径。

<details>
<summary><strong>代码与实验记录</strong></summary>

| 目录 | 内容 |
| --- | --- |
| [free](free/) | 草拟器、打包重编码、采样与验证 |
| [scripts](scripts/) · [tools](tools/) | 训练、分布式评测、任务启动与统计分析 |
| [configs](configs/) | 固定评测样例和训练配置 |
| [camera_ready](camera_ready/) · [evidence_bundle](evidence_bundle/) | 论文表格对应的实验记录、协议和分析脚本 |
| [tests](tests/) · [validation](validation/) | 回归测试和历史验证记录 |

早期适配器及其他补充实验权重未随包发布，相关对照可用已归档的实验记录复算。发布包也不含 ImageNet、VAE 参数、图像库或优化器状态。

</details>

## 🙏 致谢

感谢 [DiT](https://github.com/facebookresearch/DiT) 作者提供模型实现和预训练权重，感谢 [FREE](https://arxiv.org/abs/2511.20390) 作者提出基线方法。仓库中的严格版 FREE 权重由我们复现并训练。

## 📌 引用

```bibtex
@inproceedings{wang2027reload,
  title     = {{RELOAD}: Packed Future-State Re-Encoding for Low-Latency Exact Speculative Diffusion},
  author    = {Wang, Xirong and Han, Haozhi and Zhang, Ruge},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## 许可

作者自有代码采用 [Apache-2.0](LICENSE)，三份 EMA 权重采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。DiT 保留[上游许可证](upstream/DiT-main/LICENSE.txt)。各项授权范围见[第三方说明](THIRD_PARTY_NOTICES.md)。
