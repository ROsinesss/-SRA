# SRA cosine 与教师速度：50K→51K 单 seed 对照

日期：2026-10-28。仅新增两组，不修改论文、不覆盖旧代码或结果。

## 实验定义

| 条件 | 对齐损失 | 训练教师 EMA | 生成评估 EMA |
|---|---|---:|---:|
| `cos_ema099` | 官方 cosine，空间 token 维 `dim=1`，随后取均值 | 0.99 | 0.99 |
| `cos_ema0985` | 同上 | 0.985 | 0.99 |

- 共同起点：已有 Places365 **raw** baseline 第 50,000 步及其主干 Adam 状态，不使用旧慢速 EMA，不重置 365 类嵌入。
- 完整训练集固定 VAE latent cache，不是早期小子集；每组新增 1,000 个 optimizer updates，结束于 51,000。
- 学生 h2（物理第 3 层）与教师 h7（物理第 8 层），官方 `768→1536→768` 头。
- `lambda(k)=0.5*min((k-1)/199,1)`，局部第 1 步为 0，第 200 步为 0.5，此后保持。不使用余弦权重衰减。
- `sigma_teacher=clamp(sigma_student-0.2*U,0,1)`；共用干净 latent、噪声和实际丢弃后的类别条件。保留原预训练模型时间/速度换算。
- AdamW 学习率 `2e-5`，全局 batch 256，micro-batch 8 × 累积 32，clip=1；FP32、TF32 关闭、math SDPA。
- 每次完整 `optimizer.step()` 后，教师和独立生成 EMA 各更新一次。不是每 50 步，也不是每个 micro-batch 更新。
- 两组使用相同新 seed=0/RNG/数据流和相同初始化头；成熟源未记录完整旧 RNG/采样器历史，因此这是匹配分叉，不声称恢复原 50K 的精确旧轨迹。

官方 cosine 定义为 `1-F.cosine_similarity(a,b)`；输入 `[B,N,D]` 时 PyTorch 默认沿 `dim=1` 比较空间向量。本实验明确保留该定义，没有改成逐 token 通道余弦。系数 0.5 采用官方配置，但 200 步升权和快速教师是本地短程适配，不等于原论文的 ImageNet 长程复现。

## 旧对照与解释边界

自动只读验证并复用 `results/places365_sra_warm50k_1k_v2` 的 baseline 和 Smooth-L1 SRA raw/EMA 指标。验证协议、源权重/数据/评估输入、旧代码字节、训练完成回执和实际评估 DONE，不从手抄分数构造参考。打包时绑定已下载的原始 evidence 文件。

与旧 Smooth-L1 的比较同时改变了损失定义及最大系数 **0.2→0.5**，不能单独归因于 cosine。两个新增组之间仅改变训练教师速度。所有生成 EMA 固定为 0.99，避免把平滑速度变化误当成教师收益。

## 服务器运行（离线，无需 pip 或联网）

上传 `sra-cosine-teacher-1k-upload-2026-10-28.tar.gz` 到服务器项目根目录，然后执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-cosine-teacher-1k-upload-2026-10-28.tar.gz
bash scripts/places365_official_sit/submit_sra_cosine_teacher_1k.sh
```

只执行一次提交脚本。先排队运行两组串行训练，成功后自动运行四次串行评估，始终只用一张 A100 40G。每个作业申请 24 小时是调度上限，不是预计耗时。

依赖既有文件：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt` 及原 metadata。
- `data/places365_train_latents_official_hflip` 的 latent/labels 和原 cache metadata。
- 完整保留的 `results/places365_sra_warm50k_1k_v2` baseline/SRA 权重、日志、评估样本与回执。
- 原 VAE、ADM reference 和 Inception graph，以及已安装的 mcr2diff 离线环境。
- 原项目已有 94 个审计过的代码依赖。上传包只添加本轮文件；若旧依赖变化会中止，不自动覆盖。

预检、真实 50K 转换/下一步 Adam 数值门禁、两个 GPU 两步 smoke 和 VAE decode 都在正式训练前运行。GPU smoke 不是正式训练，也不产出 FID；正式 worker 重新加载共同源。

## 结果与恢复命令

| 目标 | 命令 / 位置 |
|---|---|
| 全部训练与评估 | 上述 `submit_sra_cosine_teacher_1k.sh` |
| 训练失败后恢复（先确认旧作业已结束） | `sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_cosine_teacher_1k.sh` |
| 仅恢复评估（训练必须完成） | `sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_cosine_teacher_1k.sh` |
| 仅收集（两组训练必须完成） | `sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_cosine_teacher_1k.sh` |
| 本地 CPU 数值与 resume smoke | `python -m unittest discover -s tests -p "test_sra_cosine_teacher_*.py" -v` |

若训练失败，原来的依赖评估任务不会运行；恢复训练成功后，需用“仅恢复评估”命令提交评估，不要以为旧 afterok 会跟随新作业。

评估使用 raw 与独立 `ema`（固定 0.99），每套 10K 样本、sample seed=42、Heun250、CFG1.5，测 FID/sFID/IS。`teacher` 单独存于 checkpoint，不被采样器误选。

正式完成后下载下面两个小文件，不需要下载庞大权重：

```text
results/places365_sra_cosine_teacher_1k_evidence_时间戳.tar.gz
results/places365_sra_cosine_teacher_1k_evidence_LATEST.json
```

检查 `LATEST.json` 的状态必须为 `COMPLETE`。`TRAINING_COMPLETE` 仅表示训练完成，`INCOMPLETE` 不表示评估成功。Evidence 包包含新日志/协议/评估指标、旧参考 JSON 和代码，不包含训练权重或图像样本。所有源权重、新 `latest.pt`/`checkpoint_final.pt` 及采样文件均留在服务器，无自动清理。

## 环境与预算

已知服务器环境：Linux glibc2.17，Python3.10.13，torch2.1.2，单 A10040G；其余主要版本见 `requirements.txt`。该清单用于记录，不要求安装。预检记录实际平台/包版本/CUDA/GPU。

额外磁盘建议预留 **至少 25 GiB**：两组 rolling/final 状态包含学生、教师、生成 EMA、Adam 与 RNG，另有四次 10K 采样及独立采样权重。精确用量取决于压缩率，旧结果不删。若任务中断重试，旧采样尝试也保留，需要额外空间。

## Data

This experiment uses the already prepared Places365 dataset latent cache in the
data directory `data/places365_train_latents_official_hflip`, the existing local
50K baseline checkpoint, and local VAE/ADM evaluation assets listed above.
The server is offline: no dataset or checkpoint download is performed by these
scripts. Keep the existing prepared data and completed baseline/SRA control
directory in place; missing inputs cause a precheck failure rather than fallback.

目前没有新结果，不预先声称 cosine 或更快教师会超过 baseline。单 seed、1K 续训与 10K 评估用于下一步决策，不作显著性或原论文完整复现结论。

官方依据：[仓库 Note](https://github.com/vvvvvjdy/SRA#-8note)、[loss.py](https://github.com/vvvvvjdy/SRA/blob/1723f85069408f6df7d11db35549575c97bfa5b2/SiT-SRA/loss.py)、[train.py](https://github.com/vvvvvjdy/SRA/blob/1723f85069408f6df7d11db35549575c97bfa5b2/SiT-SRA/train.py)。
