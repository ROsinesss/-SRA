# Top-64残差Smooth-L1：主干2e-5 / head1e-4，50K→51K

日期：2026-11-01。只新增一个single-seed、1000步实验，补齐此前未测的残差优化组合；不重训已有baseline/SRA，不修改旧代码或论文，不预设收益。

## 固定协议

| 条件 | 主干LR | head LR | 辅助损失 | 最大λ |
|---|---:|---:|---|---:|
| 新residual_top64 |2e-5|1e-4|Smooth-L1，beta0.05|0.2|
| 已有baseline（只读） |2e-5|无更新|无|0|
| 已有SRA combo（只读） |2e-5|1e-4|官方cosine dim1|0.2|

新组从相同成熟Places365 **50K raw baseline＋主干Adam状态**重新分叉，保留训练好的365类/null embedding。不是继续任何51K辅助权重。加载源LR2e-5和moment/counter后，主干LR不变，只将fresh head LR设为1e-4。head初始化seed12345，训练seed0，共同重新建立的sampler/RNG与已有匹配分叉一致；源没有完整历史RNG/sampler，不能称完全续接原50K数据流。

global batch256=micro8×32；全量Places365原图/hflip cache；FP32、TF32关闭、math-SDPA、clip1、weight decay0。LOCAL第1步λ0，第200步线性升至0.2并保持。教师EMA与独立评估EMA均0.99，每完整optimizer.step后更新一次；不使用原始慢速EMA。

学生h2，原官方768→1536→768投影头；教师同次前向取h2/h10，分别逐图去空间均值。在原中心化空间用h2岭回归预测h10并相减，再做Top-64对称软ZCA，输出仍是768通道。最终用原768通道ambient Smooth-L1 mean，beta0.05，不使用cosine、紧凑PCA64头、学生Q、patch权重、token L2、时间门控或cosine权重衰减。

全global batch全部B×N token累计Σss/sd/dd，统计EMA0.95；ridge为0.01乘平均浅层方差，epsilon0.05。第1步末和之后每50步末刷新A/W，当前loss只用上一完成变换；协方差按同一个A重构残差矩阵。每次teacher输入与student共享clean latent/Gaussian noise/实际drop后的标签，teacher_sigma仍是clamp(student_sigma−0.2U,0,1)，不改为0.1倍。

新run key为`places365_sra_residual_sl1_headlr_1k_v1`。latest保存student、teacher、独立eval EMA、Adam、sampler、全部RNG和VERSION2矩阵/计数。恢复检查loss/beta、LR、条件、源身份、步数和矩阵一致；不能复用旧cosine或高LR断点。final checkpoint、latest、statistics.pt及所有样本均保留，不自动清理。

## 对照与解释

SUMMARY中主比较为新残差减已有**同主干LR baseline**和**SRA combo**；保留raw/EMA和FID/sFID/IS。另读实际旧Smooth-L1残差（主干/head均2e-5）及最新高LR Smooth-L1残差（主干/head均1e-4）：

- 新组与旧低LR Smooth-L1残差相比只改变head LR。
- 新组与高LR Smooth-L1残差相比只改变主干LR。
- 新组与SRA combo的主干/head LR和λ相同，但教师目标与loss均不同，是配方比较，不是只改目标的消融。
- λ数值相同不表示cosine和Smooth-L1的实际约束强度相同。Top64/白化不证明留下纯语义或删去纯噪声。

所有历史输出从真实已完成协议、原指标、源/评估输入及DONE证书验证后只读复用。绑定1078份已有JSON及最新高LR358份JSON，共1436份，不能重新命名cosine残差冒充Smooth-L1。缺失/改变就停止，不静默换baseline或使用未完成指标。主要评价仍为新raw FID相对同协议baseline；单seed调参后观察不作为显著性、稳健收益或完整原论文复现。

## Data / 既有离线输入

The dataset is the existing prepared Places365 latent cache at `data/places365_train_latents_official_hflip`; no network download or installation is used.

服务器保留：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及run_metadata.json。
- 全量cache的latents.npy/labels.npy/metadata及原VAE、ADM reference、Inception graph。
- 先前warm50k_v2、cosine_teacher、cosine_ablation、cosine_combo、cosine_targets各run的原JSON/权重/样本，以及最新`results/places365_sra_backbone_lr_1k_sl1_v1`三组结果；不要移动或清理。
- 154份已上传旧依赖代码保持不变。这个增量包只加新文件，不覆盖旧实验。

## 上传、解压、一次提交

上传`sra-residual-sl1-headlr-1k-upload-2026-11-01.tar.gz`到服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-residual-sl1-headlr-1k-upload-2026-11-01.tar.gz
bash scripts/places365_official_sit/submit_sra_residual_sl1_headlr_1k.sh
```

只提交一次：一个新训练作业，再由afterok自动接两个串行raw/EMA评估；最多占一张A10040G。两个作业各24h是调度上限，不是实际耗时预测。建议至少20GiB额外空间，重试可能更多。不需手工SHA、不装库、不联网。

新namespace实际执行成熟源转换门禁、两步完整模型GPU smoke与VAE decode；通过后正式worker重新加载源及RNG，不将smoke计入1000步。首步λ0/head无梯度，第二步辅助梯度必须存在。门禁只证明转换/运行路径，不证明FID改善。

| 结果或操作 | Exact command |
|---|---|
| 新组训练＋自动两套评估 |上面的submit脚本|
| 中断训练恢复，先确认原作业已结束 |`sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_residual_sl1_headlr_1k.sh`|
| 只恢复评估 |`sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_residual_sl1_headlr_1k.sh`|
| 仅收集证据 |`sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_residual_sl1_headlr_1k.sh`|
| 本地tiny/workflow测试 |`python -m unittest discover -s tests -p 'test_sra_residual_sl1_headlr_*.py' -v`|

若原训练失败，旧afterok评估不会自动跟随新恢复训练。恢复成功后另行提交eval，不要重复盲交整套submit脚本。

## 评估和下载

raw和独立EMA各10K样本，sample seed42、Heun250、CFG1.5，同VAE/reference/Inception。不是50K评估，不与早期50K采样指标混表。采样/评估都由上表命令运行，summary同时保留与已有baseline/SRA和两套残差对照的差值。

完成后下载两份小文件，不下载大权重：

```text
results/places365_sra_residual_sl1_headlr_1k_evidence_时间戳.tar.gz
results/places365_sra_residual_sl1_headlr_1k_evidence_LATEST.json
```

LATEST需为COMPLETE，而非仅TRAINING_COMPLETE。完整新权重、矩阵、samples留服务器，证据包仅含小JSON与源码。

## Environment / 验证边界

服务器为既有Python3.10.13、torch2.1.2、CUDA12.1、Linux glibc2.17、单A10040G；requirements只记录已部署依赖，不能执行安装升级。实际环境会写入PROTOCOL。程序记录seed并使用既有确定性配置，但不保证跨硬件/库版本逐位一致。

Windows本地只做CPU tiny和workflow检查，不代表实际A100门禁、1000步训练或FID已成功。用户在离线服务器运行重任务，回传后再验收结果。本轮为私人研究实验，不启动公开发布、badge或DOI流程。
