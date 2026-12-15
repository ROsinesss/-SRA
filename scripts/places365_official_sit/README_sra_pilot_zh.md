# SRA 单 seed 对照

这是 SRA 在现有 Places365 1000-step 微调协议下的迁移对照，不是原论文完整 ImageNet 训练复现。

## 固定设置

- student h2 → EMA teacher h7，零起始索引，即官方第 3 → 8 个 block。
- EMA 0.9999，初始化复制学生，每个 optimizer step 后更新。
- 教师与学生共享图片、噪声和实际 CFG dropout 标签。代码时间从噪声到数据，teacher_t=min(student_t+U(0,0.2),1)。
- 原始 token 特征，768→1536→768、SiLU 投影头，Xavier uniform / zero bias。Smooth-L1 beta=0.05，均值归约，系数 0.2，从第 1 步覆盖全部时间，不做 warmup、归一化、白化、空间中心化或浅层回归。
- 单 seed 0，1000 steps，microbatch 8×accumulation 32，AdamW lr=2e-5、weight_decay=0，与已有 baseline 相同。保留 baseline 的 FP32/TF32、无梯度裁剪配置，不复制原论文长训练优化器配方。
- 独立 head seed=12345 与 teacher-time RNG，避免改变 baseline 的学生噪声、时间和标签 dropout 随机流。
- 最终使用 raw student，10K samples、sample seed42、Heun250、CFG1.5 first3channels；FID/sFID/IS 与既有 baseline 和 DINO full 比较。不是 50K 评估。

## 来源

- https://arxiv.org/html/2505.02831v2
- https://github.com/vvvvvjdy/SRA/blob/main/SiT-SRA/models/sit.py （SimpleHead 和 block 索引）
- https://github.com/vvvvvjdy/SRA/blob/main/SiT-SRA/loss.py （时间配对和 Smooth-L1）
- https://github.com/vvvvvjdy/SRA/blob/main/SiT-SRA/train.py （EMA 0.9999，早期辅助系数 0.2）

以上于 2026-10-15 核对。官方 head 随模型一起初始化，本实验单独初始化并隔离 RNG。教师不使用 head，因此不维护无作用的 EMA head。保留我们已有初始化、数据和评估方式，是有意的迁移协议差异。

## 使用

增量包依赖服务器现有代码、配对缓存、共享初始化和 teacher_mechanism_serial_v1 的 baseline/full 结果及权重。不需要联网或外部教师下载。前检会验证这些内容，不会自动重训旧实验。

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-sra-pilot-upload-2026-10-15.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_pilot.sh
```

默认依次运行独立 4-step GPU smoke、正式训练、最终评估、结果打包。失败后重提同一命令可从 latest.pt 恢复，训练每 100 步保存（并保存第 1 步）。不保存全部中间大权重，不删除旧实验。正式与 smoke 目录隔离。

下载 `results/places365_sra_pilot_v1_RESULTS.tar.gz`。包内含协议、日志、最终指标、baseline/full 对照及代码，不含大权重与采样数组。服务器保留最终 student、teacher、projector 以及包含 optimizer/RNG/sampler 的 latest.pt，可后续分析或恢复。请预留训练状态和 10K 采样存储空间。

该实验只回答短预算下是否有效，不据单 seed 宣称显著性或复现原论文提升幅度。GPU smoke 与真实指标必须在服务器运行后确认。
