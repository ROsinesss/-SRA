# SRA cosine：辅助强度与投影头学习率，50K→51K 单 seed

日期：2026-10-29。本轮只新增 A、B 两组，不改旧代码、旧结果或论文。

| 条件 | cosine最大λ | 主干学习率 | 投影头学习率 | 教师 / 评估EMA |
|---|---:|---:|---:|---:|
| 已有cosine对照 |0.5|2e-5|2e-5|0.99 / 0.99|
| A：`lambda02` |**0.2**|2e-5|2e-5|0.99 / 0.99|
| B：`headlr1e4` |0.5|2e-5|**1e-4**|0.99 / 0.99|

A只改变最大辅助权重；B只改变新投影头的参数组学习率。两组都从同一 Places365 **50K raw baseline及主干Adam历史**开始分叉，各新增1000步，结束于51K。不是接着上一轮SRA的51K权重继续训练。

共同保持：seed=0、相同新RNG/数据流、相同365类嵌入、相同新投影头初始化、学生h2、教师h7、官方cosine空间dim1后均值、global256=micro8×32、clip1、FP32/mathSDPA。λ均在前200个局部更新线性升至各组最大值，第1步为0。教师与生成评估EMA分开保存，均在完整optimizer step后各更新一次。教师时间仍为`clamp(sigma-.2*U,0,1)`，共享干净latent、噪声及实际类别条件，无新gating或目标处理。

B只设置新head参数组的lr，不清空或重建主干Adam；checkpoint保存实际两组lr、学生/教师/评估EMA、Adam、sampler及全部RNG。恢复时会校验参数组归属、lr与完整状态，不重启warmup。

## Data / existing offline inputs

The dataset uses the existing prepared Places365 latent data directory `data/places365_train_latents_official_hflip`, including latent/label/cache metadata. No dataset download or internet access is performed. Reuse the local pretrained50K checkpoint and installed environment; missing assets cause a precheck error rather than a fallback.

服务器需要保留：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及原metadata。
- 完整`data/places365_train_latents_official_hflip`，不是旧小子集。
- `results/places365_sra_warm50k_1k_v2`内baseline/Smooth-L1完成回执、权重、样本及日志。
- `results/places365_sra_cosine_teacher_1k_v1`内cos_ema099完成回执、权重、样本及日志，以及master协议/摘要/gate。
- 原VAE、ADM reference、Inception graph与106个既有代码依赖。

历史baseline、Smooth-L1和cosine.5对照均通过原始文件与实际DONE合同验证后只读复用，不抄写指标，不重训它们。上传包只添加本轮文件，不覆盖106个旧依赖。

## 上传与运行

上传 `sra-cosine-ablation-1k-upload-2026-10-29.tar.gz` 到服务器项目根目录，执行一次：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-cosine-ablation-1k-upload-2026-10-29.tar.gz
bash scripts/places365_official_sit/submit_sra_cosine_ablation_1k.sh
```

先运行真实50K转换/下一步Adam门禁、两个完整模型两步GPU smoke和VAE decode，再正式串行训练A/B。训练作业成功后，afterok作业自动串行做4次评估，始终最多一张A10040G。每个作业24h为调度上限，不是预计耗时。不要求手工SHA校验或pip安装。

## 结果与恢复命令

| 目标 | 命令 |
|---|---|
| 完整训练＋评估 | 上述`submit_sra_cosine_ablation_1k.sh` |
| 中断训练恢复，先确认原作业已结束 | `sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_cosine_ablation_1k.sh` |
| 仅恢复评估，要求两组训练完成 | `sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_cosine_ablation_1k.sh` |
| 仅收集，要求两组训练完成 | `sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_cosine_ablation_1k.sh` |
| 本地小模型数值/续训/workflow测试 | `python -m unittest discover -s tests -p "test_sra_cosine_ablation_*.py" -v` |

若训练失败，原afterok评估任务不会运行；新训练作业恢复成功后，需要再提交“仅恢复评估”，旧依赖不会自动跟随新job。

raw与独立EMA均测FID/sFID/IS，每套10K样本、sample seed42、Heun250、CFG1.5，与历史对照完全相同。新SUMMARY分别计算A/B相对baseline、旧Smooth-L1及cosine.5对照的差值。A和B彼此同时有两项差异，不把A/B直接比较解释为单因素消融。

成功完成后只下载两个小文件：

```text
results/places365_sra_cosine_ablation_1k_evidence_时间戳.tar.gz
results/places365_sra_cosine_ablation_1k_evidence_LATEST.json
```

LATEST状态必须为`COMPLETE`，而非仅`TRAINING_COMPLETE`。证据包包含新日志、协议、原始指标、历史参考JSON和代码，不含大权重/NPZ。所有源、新rolling/final权重及样本留在服务器，不自动清理。建议另预留至少25GiB，若中断采样重试需更多空间。

## 环境与解释边界

已知服务器Linux glibc2.17、Python3.10.13、torch2.1.2、单A10040G；主要既有版本见requirements.txt，仅用于记录，不要求安装。预检记录实际环境。CPU小模型测试不代替A100完整门禁和实际训练。

本轮没有新结果，不能预先声称小λ或大head学习率有收益。raw FID为预先指定主要比较，EMA为配对参考，保留sFID/IS。辅助损失下降不等于生成改善；单seed1K与10K采样只用于筛选，不作显著性、统计等价或原论文完整复现声明。
