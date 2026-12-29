# 模型权重

[English](MODELS.md) · **简体中文**　|　[返回首页](../README.zh-CN.md) · [复现指南](REPRODUCING.zh-CN.md)

在 GitHub 的 [**Releases**](https://github.com/RaySmith25/RELOAD/releases/tag/v1.0.0) 页面获取 `RELOAD-weights-v1.0.0.zip`，解压到仓库根目录。解压后会生成 `checkpoints/` 目录。若只在 CPU 上复算论文统计结果，可直接阅读[复现指南](REPRODUCING.zh-CN.md#cpu-统计复算)，无需下载权重。

| 模型 | `checkpoints/` 中的文件名 | 选用步数 | EMA 张量数 |
| --- | --- | ---: | ---: |
| Stage I 基础模型 | `parallel_dflash_1block_weighted8_bf16_step180120.pt` | 180,120 | 26 |
| 主实验 Role-LoRA | `role_lowrank8_dflash180120_effect_full8000_step007000.pt` | 7,000 | 64 |
| 复现的严格版 FREE | `free_drafter_256_fullblock_tf32.pt` | 180,120 | 23 |

三份导出文件包含指数移动平均（EMA）张量、训练步数和加载所需的少量元数据。每个张量都已与原始训练文件核对，数值和数据类型一致。

Stage II 文件包含两个分支。训练持续至 8,000 步，主实验选用第 7,000 步的 EMA，配套的基础模型为 180,120 步。表 2 中的 84,056 步基础模型和后续 Rank8 实验各自使用独立训练的适配器，这些权重未随本包发布。

## 校验三份导出文件

在仓库根目录运行以下命令。第一条命令假定权重压缩包已经放在当前目录，若已解压，可跳过这条命令。

```bash
python -m zipfile -e RELOAD-weights-v1.0.0.zip .
python tools/reproduce.py check --drafters
```

启动器在加载前逐块读取文件并计算 SHA-256。[权重清单](../WEIGHTS_MANIFEST.json)中的 `bytes` 和 `sha256` 分别表示导出文件的大小和校验值。`training_file_sha256` 对应[论文记录](../camera_ready/protocol/checkpoints.json)中的原始训练文件。移除优化器状态和无关元数据后，文件哈希会变化。请使用导出文件的 `sha256` 核验下载内容。

## 获取官方目标模型

请先阅读 [DiT 许可条款](https://github.com/facebookresearch/DiT#license)。主实验使用 ImageNet-256 上的官方 DiT-XL/2 权重。如果本地已有同名文件，直接运行最后一条命令校验即可。

```bash
mkdir -p checkpoints
curl --fail --location https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt -o checkpoints/DiT-XL-2-256x256.pt
python tools/reproduce.py check --weights
```

官方目标模型应有的 SHA-256 为 `9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521`。目标模型、VAE 和 ImageNet 需要分别获取。主实验只对潜空间采样计时，因此运行推理基准无需图像解码、VAE 或 ImageNet 训练集。

## 用途与署名

研究固定后验方差的 DiT-XL/2 目标链时，请遵循[八卡主实验协议](REPRODUCING.zh-CN.md#八卡主实验)。发布的 EMA 支持推理和 Stage II 初始化。若需完整恢复训练，须另有可信的训练状态。运行时间受硬件、软件环境和并发负载影响，其他模型或采样日程的表现需单独评估。

三份 EMA 导出文件中属于作者的权利按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授权。请注明作者 Xirong Wang、Haozhi Han 和 Ruge Zhang，标明使用的 RELOAD 检查点及发布版本，附上许可证链接并说明所做修改。压缩包内含完整许可文本和署名说明。上游组件的使用条件见[第三方说明](../THIRD_PARTY_NOTICES.md)。
