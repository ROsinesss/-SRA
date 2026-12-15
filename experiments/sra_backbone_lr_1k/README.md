# 主干LR1e-4：baseline / cosine SRA / Smooth-L1 Top-64残差，50K→51K

日期：2026-10-31。新增三个单seed、1000步实验，不改旧实验或论文，不预设更高学习率有效。

| 条件 | 教师目标 | 对齐损失 | 主干LR | fresh投影头LR | 最大λ |
|---|---|---|---:|---:|---:|
| baseline |不回传辅助损失 |无 |1e-4|1e-4，但全程无梯度/Adam更新 |0|
| sra |原始在线教师h7 |cosine |1e-4|1e-4|0.2|
| residual_top64 |h10空间中心化，减h2岭回归预测，再Top-64对称软白化 |Smooth-L1，beta0.05 |1e-4|1e-4|0.2|

三组都从同一个成熟Places365 **50K raw baseline权重＋主干Adam状态**重新分叉，各新增1000步到51K，不是继续任何51K辅助组。源checkpoint记录的LR是2e-5；加载并验证原Adam后，仅把运行参数组LR设为1e-4，保留所有moment/counter和已训练365类/null嵌入，不重置优化器或重新初始化主干。fresh head初始化及fork RNG相同。

## 主要比较与低LR对照

必须先比较本轮高LR辅助组与本轮新高LR baseline，不能只拿它们与旧2e-5 baseline比较后宣布辅助收益。历史输出只读复用，不自动重训：

| 当前高LR条件 | 对应已有主干2e-5条件 | 说明 |
|---|---|---|
| baseline |warm50k_v2 baseline |旧head LR不同，但head始终无梯度/Adam更新 |
| sra |cosine combo，λ0.2/head1e-4 |除主干LR外保留原配方 |
| residual_top64 |原warm50k_v2的Top64 Smooth-L1，主干/head均2e-5 |主干与head LR同时改变，不是纯主干LR消融 |

SUMMARY的`deltas`是本轮辅助组减本轮baseline；`matched_lr_changes`是每条件减对应低LR版本；`gain_change`是两个配置下辅助收益差值之差。`low_lr_caveats`明确残差组改变了两处LR。FID/sFID负差有利，IS正差有利。这些仍是单次描述，不是显著性或因果机制检验。历史参考额外绑定原Top64 Smooth-L1的118份JSON，不能把上一轮cosine残差重新命名为Smooth-L1参考。

本轮“原始SRA”指原始h7教师内容，保留此前确认的官方后续cosine损失；用户已指定残差组改回原来的Smooth-L1 beta0.05。两辅助组因此同时存在教师目标和对齐损失差异，不能称为只改目标的对照。EMA0.99和短预算等也与论文长程设置不同；只把LR设成论文数值不构成完整论文复现。

## 固定训练与恢复

seed0；全量Places365原图/hflip latent cache；global256=micro8×32；FP32、TF32关闭、math-SDPA、clip1、weight decay0。学生h2，官方768→1536→768投影头；SRA cosine严格沿[B,N,D]的dim1（空间patch轴），再平均[B,D]，不改成每token通道cosine。残差组使用官方Smooth-L1 beta0.05，在原768维坐标上求均值，没有cosine或学生Q。

辅助组LOCAL第1步λ0，第200步升到0.2后固定。baseline全1000步FM-only backward，head.grad=None，不产生head Adam状态；仍保留与原始SRA一致的诊断前向/RNG消耗，不偷偷变数据流。教师时间仍为`clamp(sigma_student−0.2U,0,1)`，共享clean latent、Gaussian noise与实际类别drop，没有时间门控、Patch权重、token L2或辅助权重余弦衰减。

训练教师与独立评估EMA均0.99，每完整optimizer.step后各更新一次；评估EMA不提供训练目标。latest保存model、teacher、evaluation EMA、Adam、sampler及全部RNG，恢复时保留高LR和LOCAL warmup、条件对应loss类型，不接受旧2e-5、旧cosine残差或其他条件断点。新run key为`places365_sra_backbone_lr_1k_sl1_v1`，不能复用之前全cosine方案目录。

残差组沿用已验证VERSION2 OnlineResidual：同一次teacher forward提取h2/h10并逐图去空间均值；整个global batch全部B×N token先累计Σss/sd/dd，统计EMA0.95；ridge为0.01乘平均浅层方差。第1步末及每50步末刷新A/W，当前loss使用上一完成的变换。对残差最大64特征值使用`(eigenvalue+0.05)^−1/2`，其余增益0，对称回投768通道。不改PCA64头、不乘学生Q。全部矩阵与刷新计数写入完整恢复状态，最终另存statistics.pt和statistics_summary.json。秩64不证明留下的是纯语义或无噪声信息。

## Data / 既有离线输入

The dataset is the existing prepared Places365 training latent cache at `data/places365_train_latents_official_hflip`. No network download or installation is used.

服务器保留：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及原metadata。
- 全量3,606,920行cache，不是旧small subset。
- `results/places365_sra_warm50k_1k_v2`、`places365_sra_cosine_teacher_1k_v1`、`places365_sra_cosine_ablation_1k_v1`、`places365_sra_cosine_combo_1k_v1`、`places365_sra_cosine_targets_1k_v1`的既有JSON、权重和样本；尤其保留warm50k_v2/top64的原Smooth-L1权重和statistics。
- 原VAE、ADM reference、Inception graph与142个不可变旧代码依赖。

旧结果通过实际协议、原始指标和完成合同核验后只读复用。只有运行主干LR2e-5→1e-4是允许的共同配置差异，其他optimizer参数、cache、源与评估输入仍严格一致。缺失或改变时停止，不静默换配置。用户无需手工SHA检查，不生成单独哈希文件。

## 上传、在线解压、一次提交

上传`sra-backbone-lr-sl1-1k-upload-2026-10-31.tar.gz`到项目根目录后：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-backbone-lr-sl1-1k-upload-2026-10-31.tar.gz
bash scripts/places365_official_sit/submit_sra_backbone_lr_1k.sh
```

只提交一次。一个训练作业内串行跑三个新组，afterok自动接六次串行raw/EMA评估，最多占一张A10040G。两个作业各24h是调度上限，不是耗时预测。

新namespace必须实际通过源转换/共同梯度Adam门禁、三组各两步完整模型GPU smoke和VAE decode，不能复制旧PASS。源转换门禁验证原源LR2e-5下转换正确；实际smoke与正式训练使用新运行LR1e-4，两者不是同一检查。baseline smoke的两步head均无梯度，辅助组第1步无、第2步有。smoke之后正式worker重新加载源和RNG，不把smoke更新计入1000步。

| 操作 | 命令 |
|---|---|
| 三组训练＋自动依赖评估 |上面的submit脚本 |
| 中断训练恢复，先确认原作业已结束 |`sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_backbone_lr_1k.sh` |
| 只恢复评估 |`sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_backbone_lr_1k.sh` |
| 仅收集 |`sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_backbone_lr_1k.sh` |
| 本地CPU测试 |`python -m unittest discover -s tests -p 'test_sra_backbone_lr_*.py' -v` |

如果原训练失败，原afterok评估不会自动跟随新恢复作业；恢复训练完成后需单独提交eval。不要重复盲交整套提交脚本。无需`source activate`、装库或联网。

## 结果、下载与存储

raw和独立EMA都评估FID/sFID/IS，各10K样本、seed42、Heun250、CFG1.5、相同VAE/reference/Inception。raw FID是预定主要指标，EMA和其他指标配对保留。

| 输出 | 内容 | 生成命令 |
|---|---|---|
| `<condition>/train/sra` |完整latest、final、metadata、训练记录、DONE，残差另存矩阵 |上述train |
| `<condition>/eval/sra/model`和`ema` |六套采样、ADM原始指标、DONE |自动eval |
| `SUMMARY.json` |同高LR内部对照、匹配低LR变化及收益变化 |各阶段自动collect |

完成后只下载：

```text
results/places365_sra_backbone_lr_1k_sl1_evidence_时间戳.tar.gz
results/places365_sra_backbone_lr_1k_sl1_evidence_LATEST.json
```

LATEST必须是COMPLETE，不是仅TRAINING_COMPLETE。证据包只有小JSON和代码，不含大权重/NPZ。全部新旧权重、矩阵和样本留服务器，不自动清理。建议至少45GiB额外空间，重试可能更多。

## Environment / 未验证边界

服务器使用既有Python3.10.13、torch2.1.2、CUDA12.1、Linux glibc2.17、单A10040G。requirements只记录已有依赖，不执行安装升级。

Windows本地tiny CPU测试不代表真实A100训练/FID成功，也不代表Bash/Slurm已在本地运行。本轮为私人单seed短预算实验，不是公开artifact或投稿制品；不改论文，不声称稳健收益或原论文完整复现。
