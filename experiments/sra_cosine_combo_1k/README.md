# SRA cosine：λ0.2＋投影头LR1e-4，单seed 50K→51K

日期：2026-10-30。只新增一个组合组，不改旧代码、旧结果或论文。没有预设新组有收益。

| 条件 | cosine最大λ | 主干LR | 新投影头LR | 教师/生成评估EMA |
|---|---:|---:|---:|---:|
| 原cosine |0.5|2e-5|2e-5|0.99/0.99|
| A（已完成） |0.2|2e-5|2e-5|0.99/0.99|
| B（已完成） |0.5|2e-5|1e-4|0.99/0.99|
| combo（本轮） |**0.2**|2e-5|**1e-4**|0.99/0.99|

本轮从同一Places365成熟baseline的**raw50K权重＋主干Adam历史**重新分叉，训练1000步至51K；不是继续A/B的51K权重。保留已训练365类/null嵌入，相同seed0、新RNG/数据流与fresh head初始化。新投影头使用1e-4，主干保持2e-5，不清空主干moment或counter。

共同设置保持：学生h2、教师h7、官方cosine默认dim1后取均值，λ在局部第1步为0、第200步升至0.2、随后固定；teacher_sigma=clamp(sigma−0.2U,0,1)，共享clean latent/noise/实际类别drop，没有gating、残差或白化。global256=micro8×32，FP32/TF32关闭/math-SDPA，clip1。训练教师与生成评估EMA分开保存，均在完整optimizer.step之后更新一次。

原baseline、cosine、A、B通过原协议、原始JSON、DONE合同与输入/源码身份验证后只读复用，不重新训练，不手抄指标。baseline不是上表2×2系数/头LR网格内部的cell。组合收益未必相加，描述性交互项为combo−A−B＋原cosine，不用于统计显著性判断。

## Data / 既有离线输入

The dataset is the existing prepared Places365 training latent cache at `data/places365_train_latents_official_hflip`; no downloads are performed.

服务器保持这些既有内容：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及原metadata。
- 完整full缓存`data/places365_train_latents_official_hflip`，不是旧small subset。
- `results/places365_sra_warm50k_1k_v2`的baseline/Smooth-L1原JSON回执、权重与样本。
- `results/places365_sra_cosine_teacher_1k_v1`的cos_ema099原JSON回执、权重与样本。
- `results/places365_sra_cosine_ablation_1k_v1`内A/B已完成的原JSON回执、权重、样本。
- 同一VAE、ADM reference、Inception graph与118个旧代码依赖。

程序不联网、不要求新数据或权重、不要求pip安装或手工SHA检查。缺少或改变输入会停止，不降级更换配置。历史大样本/权重也会按其DONE合同只读验证，不删除。

## 上传与一次提交

上传`sra-cosine-combo-1k-upload-2026-10-30.tar.gz`到项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-cosine-combo-1k-upload-2026-10-30.tar.gz
bash scripts/places365_official_sit/submit_sra_cosine_combo_1k.sh
```

只执行一次提交。先训练一个组，afterok自动开始两次串行raw/EMA评估，最多一张A10040G。新namespace中必须实际通过真实源转换/下一步Adam门禁、完整模型两步GPU smoke与VAE decode，才进入正式训练；不能挪用旧PASS。

| 操作 | 命令 |
|---|---|
| 训练＋自动依赖评估 |上面的submit脚本 |
| 中断训练恢复，先确认原作业结束 |`sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_cosine_combo_1k.sh` |
| 只恢复评估 |`sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_cosine_combo_1k.sh` |
| 仅收集结果 |`sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_cosine_combo_1k.sh` |
| 本地CPU测试 |`python -m unittest discover -s tests -p 'test_sra_cosine_combo_*.py' -v` |

若原训练失败，原afterok评估不会运行；恢复训练成功后需再提交“只恢复评估”，旧任务不会自动改为依赖新job。每作业24h为调度上限，不是预计耗时。

## 结果与存储

raw、独立生成EMA均测FID/sFID/IS，各10K样本、sample seed42、Heun250、CFG1.5、相同reference与图像评估网络。raw FID仍为主要比较，EMA与其他指标配对报告；不凭某个更好的数值切换主要结论。

| 输出 | 内容 | 生成命令 |
|---|---|---|
| `combo/train/sra` |full latest、final、metadata、每10步日志与完成合同 |上述train阶段 |
| `combo/eval/sra/model`及`ema` |两套采样、原始ADM指标、DONE |自动eval阶段 |
| `SUMMARY.json` |对baseline/原cosine/A/B的差值与描述性交互项 |各阶段自动collect |

完成后只下载：

```text
results/places365_sra_cosine_combo_1k_evidence_时间戳.tar.gz
results/places365_sra_cosine_combo_1k_evidence_LATEST.json
```

LATEST须为`COMPLETE`，不是`TRAINING_COMPLETE`。只返回小证据，不含大权重/NPZ。全部旧文件、新rolling/final权重及样本留在服务器，不自动清理。建议至少15GiB额外空间；采样失败重试可能需要更多。

## Environment / 解释边界

服务器沿用Python3.10.13、torch2.1.2、Linux glibc2.17、单A10040G；requirements只记录既有环境。Windows本地tiny CPU测试不代替真实A100门禁、训练或FID。

本轮只新增一个单seed1000步筛选组，不扩大规模。不能预先保证收益可叠加，不把单seed/单采样seed微小差异称为显著或稳健复现，不把辅助强度诊断直接当成最终FID成因。本轮不依赖或重新执行此前只读梯度诊断。
