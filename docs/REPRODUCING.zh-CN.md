# 复现 RELOAD

[English](REPRODUCING.md) · **简体中文**　|　[返回首页](../README.zh-CN.md) · [模型权重](MODELS.zh-CN.md)

以下命令均在仓库根目录执行。请保留 `camera_ready/` 和 `evidence_bundle/` 下的原始文件，将新结果写到 `outputs/`。运行校验脚本时请保持 Python 断言启用。

## 复现范围

| 任务 | 入口 | 可完成的工作 |
| --- | --- | --- |
| 复算论文表 1–5 | [camera_ready/verify.py](../camera_ready/verify.py) | 在 CPU 上读取已有记录，复算配对估计、训练成本和每轮耗时 |
| 核对附录结果 | [evidence_bundle/verify_evidence.py](../evidence_bundle/verify_evidence.py) | 将部分实验结果与归档汇总值比对，详见[表格索引](../evidence_bundle/EVIDENCE_MAP.md) |
| 重新运行主实验 | [tools/reproduce.py](../tools/reproduce.py) | 使用三份已发布的 EMA 和官方 DiT 目标模型运行表 1 的评测协议 |
| 独立训练 | [训练配置](../configs/training/)和[训练脚本](../scripts/train_free.py) | 训练 Stage I、Stage II 和严格版 FREE，生成新权重 |
| 查看其他附录实验 | [协议字段说明](../evidence_bundle/PROTOCOL_FIELDS.md) | 补充实验的适配器、全部筛选运行、实时缓存观察器、图像及特征库和端到端质量评测工具未完整随包提供 |

## CPU 统计复算

只需 Python 3.10 或更高版本和 NumPy。建议单独创建虚拟环境，避免与 CUDA 依赖冲突。

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r evidence_bundle/requirements-analysis.txt
python tools/reproduce.py check
python camera_ready/verify.py
python evidence_bundle/verify_evidence.py
python -m unittest discover -s evidence_bundle -p 'test_*.py'
python evidence_bundle/seed_extension.py
python tools/summarize_run.py evidence_bundle/evidence/primary_latency/u2_g8_paper_three_strict256.json --output outputs/primary_statistics.json
```

Windows PowerShell 下可使用 `.\.venv-analysis\Scripts\Activate.ps1` 激活虚拟环境。汇总脚本会拒绝覆盖已有文件，重复运行时请更换输出文件名。

- **表 1** 按样例编号排列 256 组固定配对，每组包含三种方法。使用 Python 随机种子 20260831，对配对样例重采样 50,000 次。严格版 FREE 与 RELOAD 的平均延迟之比为 1.111221。两份主实验记录来自同一轮实验。
- **表 2** 采用第 84,056 步基础模型和重新适配 7,000 步的独立适配器。每种采样日程使用 128 组独占设备上的配对样例。共享设备时，并发任务使计时结果反转，因此两次运行分开报告。两种核算方式估得早期 RELOAD 分别消耗 168.25 和 170.46 GPU 小时，严格版 FREE 为 166.70，完整 RELOAD 为 409.90。两种估计值之间的范围不代表统计置信区间。详见[成本核算输入](../camera_ready/protocol/early_budget.json)。
- **表 3** 归档的七组配置包括正文列出的四组单卡实验。各组结果应在同一轮实验内比较。
- **表 4 和表 5** 共用另一台 A100 服务器上采集的计时记录。按有序图像编号配对，并以整个批次为单位重采样。这两张表和表 2 均使用 NumPy 随机种子 20261107，重采样 20,000 次。详见[统计协议](../camera_ready/README.md)。
- **表 20 和表 21** 的训练种子分析复用了匹配适配实验中的一组配对记录，详见[筛选规则与计时排除项](../evidence_bundle/evidence/adaptation_seeds/README.md)。
- **表 42 和表 43** 的参考样本来自目标采样器。这里的指标衡量与目标采样器的吻合程度，与使用 ImageNet 真实图像作为参考的 FID 含义不同。

`camera_ready/` 的清单用于核对 SHA-256 和文件大小。证据校验器检查文件大小以及部分统计结果。根目录 `FILES.csv` 用于检查发布文件是否齐全。协议中的训练文件哈希对应原始文件，导出权重的校验方法见[模型权重说明](MODELS.zh-CN.md)。

## GPU 环境

主实验使用 Linux、Python 3.10.20、PyTorch 2.11.0+cu128 和 8 张 NVIDIA A100-SXM4-80GB。[GPU 依赖清单](../requirements-gpu.txt)固定了直接依赖的版本，间接依赖版本可能不同。

```bash
python3.10 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt
python tools/reproduce.py check
CUDA_VISIBLE_DEVICES='' MKL_CBWR=COMPATIBLE python -m pytest -q -p no:cacheprovider
```

PyTorch 回归测试在 CPU 上使用小模型运行。在一次 Windows CPU 检查中，PyTorch 2.7.1 的默认数学运算后端在缓存上下文等价性测试的 24 个数值中产生了一个约 5.96 × 10⁻⁸ 的偏差。在启动 Python 前设置 `MKL_CBWR=COMPATIBLE` 后，[102 项 CPU 测试](../validation/cpu_regressions.json)全部通过，保留了原来的零容差断言。此设置只用于 CPU 测试。[单卡两个样例的试运行记录](../validation/smoke.json)记录于发布前，未在本次 CPU 测试中重复运行。

## 八卡主实验

先按[模型权重说明](MODELS.zh-CN.md)准备权重。在已获分配的 Linux 节点上运行，确保 NCCL、`nvidia-smi` 和 `/proc` 下的进程信息可用。设备编号使用物理 GPU 索引，请只使用当前任务获分配的设备。

```bash
python tools/reproduce.py check --weights
python tools/reproduce.py smoke --devices 0 --cases 2 --output outputs/smoke.json
python tools/reproduce.py benchmark --devices 0,1,2,3,4,5,6,7 --output outputs/main256.json
python tools/summarize_run.py outputs/main256.json --output outputs/main256_summary.json
```

在推理命令末尾附加 `--dry-run` 可预览启动命令，预览时仍会校验权重。单卡两个样例用于检查采样器能否运行。复现表 1 需要八卡命令，它会在[固定样例集](../configs/locked256.json)上比较顺序采样 Target、严格版 FREE 和 RELOAD。目标链采用固定后验方差的 DDPM-1000，CFG 为 1.5。主实验使用共享因果噪声、合并后的 Role-LoRA 和严格的样本级验证。

启动器先检查设备是否空闲，随后每两秒采集一次进程占用信息。报告耗时前请检查 `outputs/main256.occupancy.json`，确认返回码为 0、至少采集过一次、无失败项且 `exclusive: true`。该检查是定期抽样。调度、其他任务和硬件均可能改变实际耗时，请将新计时与归档记录分开。

## 训练

准备官方 [DiT 目标模型](MODELS.zh-CN.md)、按 ImageFolder 格式组织的 [ImageNet](https://www.image-net.org/download) 训练集，以及本地 Diffusers 格式的 [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse)。将 `IMAGENET_TRAIN` 指向包含各类别子目录的训练集目录，将 `VAE_DIR` 指向本地 VAE 目录。每条命令独立启动一次训练。若要适配自己训练的基础模型，请先完成 Stage I。

```bash
python tools/reproduce.py train --stage stage_i --devices 0,1,2,3 --data-root "$IMAGENET_TRAIN" --vae "$VAE_DIR"
python tools/reproduce.py train --stage stage_ii --devices 0 --data-root "$IMAGENET_TRAIN" --vae "$VAE_DIR"
python tools/reproduce.py train --stage strict_free --devices 0,1,2,3 --data-root "$IMAGENET_TRAIN" --vae "$VAE_DIR"
```

- Stage I 训练至 180,120 步。Stage II 训练至 8,000 步，期间保存多个候选检查点，包括第 7,000 步。严格版 FREE 在指定数据子集上训练 120 个 epoch。配置详见论文表 8。
- **Stage II 默认使用发布的 Stage I EMA。** 若要使用自己新训练的基础模型，先将 [stage_ii.yaml](../configs/training/stage_ii.yaml) 中的 `training.initial_drafter_checkpoint` 改为 `outputs/training/stage_i_final.pt`。请记录基础模型来源，在与测试集不重叠的筛选集上选择检查点，固定评测样例只用于测试。
- 训练命令使用 `--dry-run` 预览时，数据和 VAE 目录必须存在。新配置、权重和占用报告写入 `outputs/training/`。重复训练前请保留原有输出。完整训练状态可能包含优化器和本地路径，请勿直接公开，仅从可信文件恢复训练。
- 主实验入口会校验发布权重的哈希。独立训练的模型需单独记录权重来源并配置评测。检查点筛选方式和中途恢复训练都可能改变最终模型。

## 代码来源

[代码来源清单](../SOURCE_PROVENANCE.json)记录了主实验入口、训练与依赖快照和分析工具。公开版整理了路径，减少了机器标识信息，并加入推理权重受限加载、校验值核对和启动检查。采样器、调度器和验证方法的数学计算保持不变。公开记录保留了样例顺序、测量值和计时有效性标记。历史记录中的通用路径仅用于记录当时配置，启动新实验请使用 [configs](../configs/) 中的文件。
