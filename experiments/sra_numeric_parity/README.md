# 原版SRA与官方实现：逐数值核对

这轮不是1000步训练，也不算FID。目标只回答：**把原版SRA移植到现有项目后，是否保留了相同的数值计算与一次更新？**

Data: no external dataset download or images are required. Inputs are fixed synthetic latent tensors. The full-size check uses the existing local pretrained checkpoint documented below.

## 官方参照与范围

官方仓库：[vvvvvjdy/SRA](https://github.com/vvvvvjdy/SRA)，固定提交 `1723f85069408f6df7d11db35549575c97bfa5b2`，2026-10-17下载。

- `vendor/loss.py`、`vendor/sit.py`、`vendor/train.py`、`vendor/LICENSE`来自该提交，原始字节不修改，包内含来源与自动校验摘要。无需用户手动SHA验证。
- 真正运行原始 `SRALoss` 与原始 `SiT`，不是重新手写“官方公式”当参照。只给随机输入提供固定抽样值，并用显式接口处理时间方向。
- `train.py`不导入也不启动。从其AST提取原始 `update_ema` 函数执行，避免加载Accelerate、VAE或访问网络。
- 核对论文版Smooth-L1 beta=.05、系数.2、学生第3个block→教师第8个block（本项目h2→h7）、原始token、EMA .9999。当前官方CLI默认cosine并不等同于论文版，本轮显式选择`sml1`。
- 官方附录部分表格与正文/实现的EMA记录并不完全一致。本轮以固定提交实际`update_ema`默认值.9999作为参照，不混称所有论文版本参数统一。
- 不包含白化、残差、TopK、Patch权重、快速EMA、门控、warm-up、新教师或新方法。

## 比较两条独立路径

参照路径：固定官方SiT＋原始SRALoss＋官方EMA。

候选路径：本项目真实 `models/dit.py`，复用原 `sra_pilot.py` 的 `SimpleHead`、`student_forward`、`teacher_time`、`alignment_loss`、`update_teacher`，以及原训练循环的FM与辅助项。旧文件不修改。

现有SiT实现输出8通道、前4通道用于速度；官方SRA输出4通道。按每个patch位置的通道布局严格映射最后线性层，不能直接取权重矩阵前一半行。逐参数比较公共速度权重与梯度，并断言未使用的额外输出梯度=0。此数值映射不是重新训练/覆盖权重。

时间：官方sigma=0是数据、sigma=1是噪声，本项目r反向。因此参照接口明确执行 `r=1-sigma`、`v_sigma=-v_r`，让**同一组底层权重表示同一个物理函数**。不做此接口转换，直接把相同数字t喂给两侧会比较不同噪声状态。此包装只转换参照输入时间与速度输出符号；官方loss和SiT内部源码不改。

时间、noise与CFG-drop均固定注入，直接比较实际drop后的教师标签。这验证给定抽样下公式等价，不验证两份训练程序全局随机数调用顺序相同，也不声称两份独立训练轨迹逐步相同。

## 检查什么

| 阶段 | 核对项 |
|---|---|
| 起点 | 同一公共backbone/head参数，4/8通道严格映射 |
| 输入 | clean/noise、时间配对、学生/教师实际输入、CFG标签 |
| 前向 | h2/h7、投影输出、FM/Smooth-L1/加权总损失 |
| 反向 | 首microbatch分别计算FM/辅助项的代表性参数梯度；累积后所有公共参数梯度 |
| 更新 | 裁剪后梯度、Adam矩/step、参数更新量及更新后参数 |
| 教师 | 无反传梯度、官方EMA与移植EMA结果；另有FP64可观测增量探针，防止no-op在宽容差下通过 |
| 灵敏度 | 故意错教师时间、noise、标签、Smooth-L1 beta、学生层位，必须检出不一致 |

每个case仅2次内存中的optimizer更新，第二次覆盖已有Adam矩与EMA教师更新后的状态。每次累积2个microbatch。两套配方各自在两侧保持相同：`official_early_stage`为lr1e-4＋clip1.0；`legacy_transfer`为lr2e-5＋无clip。后者只检查原移植的数学实现，不代表该优化配方适合复现论文收益。

## 两级小测试

1. tiny：真实12个block，hidden32、4头、8×8 latent，额外激活AdaLN/输出层，避免随机初始化时“全是恒等映射、输出全零”造成空通过。每microbatch4张，含CFG空标签及teacher时间clip边界。另跑5个错误对照。
2. full：真实SiT-B/2大小（12层、768维、12头、32×32 latent），从已有 `pretrained/disploss_checkpoints/sit_b2_disploss.pt` 按旧方式加载公共backbone，仅用固定合成输入作为数值夹具。每microbatch2张，无图像数据、无DINO/VAE/ADM。这个权重不是官方发布的SRA模型，不能据此宣称已复现训练收益。

精度固定FP32，关TF32，只允许math SDPA、启用deterministic，比较容差预先固定：一般atol2e-6/rtol2e-4；**另外独立比较参数更新量**atol2e-6/rtol2e-3，避免只比较更新后的大权重掩盖一步更新错误。包含原有EMA位置编码parameter/buffer实现差异的数值容差。不自动放宽容差，不把失败吞掉。

EMA专项用两个真实投影头副本的FP64参数，按参数分别施加0.125×(序号+1)的非零差异，执行真实官方/legacy updater，严格比较最小约1.25e-5的参数增量（atol1e-12/rtol1e-9），并要求no-op与错误decay负对照被检出。实际两步训练的EMA变化可能只有1e-8，通用最终权重容差不能独立证明EMA更新正确，必须结合这个专项。

## 离线提交

沿用已有mcr2diff环境，requirements.txt记录服务器版本（torch2.1.2、torchvision0.16.2、timm1.0.27、numpy1.26.3），**不需要pip安装、不联网**。这是原项目的增量包，需已有models、losses及SRA移植相关模块。旧源码会由包内项目依赖摘要检查，漂移会报错，不静默替换旧代码。

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-numeric-parity-upload-2026-10-17.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_numeric_parity.sh
```

单张A10040G，先tiny后full，串行执行；最多每套case两次更新，不跑完整训练或采样。作业上限1小时，不是实测ETA。预计计算规模为分钟级，具体以环境和NFS读取为准。所需磁盘主要是小型JSON报告和源码，不生成新大ckpt、采样数组，不修改或清理已有结果。

| 要得到的结果 | 命令 |
|---|---|
| 本地CPU小检查 | `python experiments/sra_numeric_parity/run.py --suite tiny --device cpu --output-root tmp/sra_numeric_parity_local` |
| 服务器完整核对 | `python experiments/sra_numeric_parity/run.py --suite all --device cuda` |
| 单元与真实路径测试 | `python -m unittest discover -s tests -p test_sra_numeric_parity.py` |

输出目录为 `results/sra_numeric_parity_时间戳_短ID/`，不复用完成缓存。最后打印唯一需要下载的 `results/sra_numeric_parity_时间戳_短ID.tar.gz`，包含REPORT.json、REPORT.md、协议/环境、归档源码与依赖摘要，不含权重。失败也会尽可能先打包报告，再返回非零退出码；不要只看Slurm FAILED就丢弃报告。

## 如何解释结果

- `ALL_NUMERIC_CHECKS_MATCH`：当前版本、给定输入、限定精度和两步更新的实现核对一致，可以作为继续验证训练收益的基础。
- `MISMATCH`：报告指出具体哪一环及参数首先不一致，应先解释差异，不启动长训练。
- `ERROR_NOT_VERIFIED`：依赖、资产或环境错误，不能当作方法不匹配或方法无效。

**通过≠已复现论文FID，也不能解释此前退化原因。** 这轮不覆盖完整VAE后验采样、数据加载、长训练日程、采样器和FID评估；不证明1K协议足够，也不保证后续增加训练会获得收益。
