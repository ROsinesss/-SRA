# Matched baseline/SRA: complete-state1000 ->3000 ->5000 continuation

Only extend the accepted fast-EMA baseline/SRA training horizon. No paper edits,
new loss, teacher, projection, whitening, data, seeds or evaluation settings.
New results are pending. This experiment tests whether a longer horizon helps;
it does not promise a crossover or replicate original ImageNet long training.

## 上传、解压、一次提交

上传 `sra-continue-5k-upload-2026-10-23.tar.gz` 到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-continue-5k-upload-2026-10-23.tar.gz
bash scripts/places365_official_sit/submit_sra_continue_5k.sh
```

**只运行一次提交脚本。** 它提交两个自动依赖的Slurm作业，各申请一张A10040G，
每个作业上限24h（不是实测耗时）。3K作业先将baseline和SRA各从1000续训到3000，
串行完成4次raw/EMA10K评估。全部成功后，5K作业才开始，从两组3000的完整状态
续训到5000，再完成4次评估。不并行占两张卡。第二作业可能先显示Dependency等待。
无需联网、安装环境或手动SHA检验。原有41份依赖只检查，不覆盖。

## 续训起点与不变项

这次延长的是 `results/places365_sra_fast_ema_1k_v1/` 的两组，不是慢EMA原版1K，
也不是残差白化/Top64组。保留当前fast-EMA适配协议，不切换回论文EMA.9999。

必须存在：

```text
results/places365_sra_fast_ema_1k_v1/PROTOCOL.json
results/places365_sra_fast_ema_1k_v1/SUMMARY.json
results/places365_sra_fast_ema_1k_v1/train/baseline/latest.pt
results/places365_sra_fast_ema_1k_v1/train/sra/latest.pt
```

还需该run已验收JSON收据/日志/评估记录。两个latest必须是step1000原完整训练状态，
含model、EMA、AdamW、sampler和Python/NumPy/Torch CPU/CUDA RNG。
仅有checkpoint_final或sampling权重不能代替；缺失会停止，不静默重跑1000步。
旧checkpoint_final/NPZ本体不参与续训来源读取，原JSON来源链仍严格核验。

Dataset: 同Places365 spc64 paired cache（23360原图/46720变体），同split seed1729、
40880训练行，已有固定VAE latent，不重新编码或抽VAE后验。
seed0、micro8×32=global256、FP32/mathSDPA/TF32-off、AdamW lr1e-4/clip1/wd0不变。
原SRA学生h2、教师h7、768→1536→768 head、Smooth-L1 beta.05、共享clean/noise/
实际CFG-drop标签、原time offset及RNG顺序全部不变。EMA保持.99。

全局计数接着1001/3001，不重置warmup；SRA权重在200步已升到.2，此后保持.2。
baseline仍只反传FM，保留未使用辅助诊断以匹配RNG，不为head创建Adam状态。
每次评估与重排队后均重新载入完整已保存RNG/sampler，不让采样改变后续训练。

已有输入继续使用：pretrained/disploss_checkpoints/sit_b2_disploss.pt、
data/places365_geometry_pilot_spc64/、pretrained/sd-vae-ft-ema/、
data/adm/places365_val256_adm_reference.npz和classify_image_graph_def.pb。
旧源码通过byte receipt检查，requirements仅记录，不要求重装。

## 输出与精确命令

新run为 `results/places365_sra_continue_5k_v1/`，子目录step_3000和step_5000。
每个子目录保留两组final（各含raw/EMA）、各一个滚动latest和四套采样。
不堆积每100步大模型，不删除任何旧/新权重、图片或失败attempt。
建议预留约40GiB含原子写入空间；这不是个人quota检测。

| Output / result | Command | 状态 |
|---|---|---|
| 3K和5K共8套raw/EMA FID、sFID、IS | `bash scripts/places365_official_sit/submit_sra_continue_5k.sh` | 待服务器运行 |
| 单独预检3K输入（GPU队列） | `sbatch --export=ALL,MILESTONE=3000,STAGE=precheck scripts/places365_official_sit/slurm_sra_continue_5k.sh` | 不训练/采样 |
| 失败后单独恢复3K | `sbatch --export=ALL,MILESTONE=3000,STAGE=all scripts/places365_official_sit/slurm_sra_continue_5k.sh` | 匹配完整断点续跑 |
| 3K全部完成后恢复5K | `sbatch --export=ALL,MILESTONE=5000,STAGE=all scripts/places365_official_sit/slurm_sra_continue_5k.sh` | 不重复旧完成阶段 |
| 最终仅重新打包 | `sbatch --export=ALL,MILESTONE=5000,STAGE=collect scripts/places365_official_sit/slurm_sra_continue_5k.sh` | 不训练/采样 |
| 本地真实小模型测试 | `python -m unittest discover -s tests -p 'test_sra_continue_5k*.py' -v` | 不代表GPU/FID复现 |

若3K作业失败/超时，依赖5K不会继续。先检查日志，不要重复提交两阶段wrapper；
诊断后可取消那个尚未运行的依赖job，按表中命令分别恢复。程序不会自动取消/重提作业。
采样中断沿用旧评估器策略，新attempt重采样，已完成且契约一致的评估跳过。

评估仍为每权重10K、sample seed42、Heun250、CFG1.5前三通道、cycle标签、同VAE/ADM。
主比较raw对raw，EMA对EMA补充；同进度SRA−baseline，不拿5K SRA与1K baseline比。
SUMMARY记录1000/3000/5000的12套metric及每点配对差值。
3K结束LATEST标记MILESTONE_3000_COMPLETE，不冒充整轮完成；5K全部评估后才为COMPLETE。

最后只下载：

```text
results/places365_sra_continue_5k_evidence_时间.tar.gz
results/places365_sra_continue_5k_evidence_LATEST.json
```

包内含两阶段JSON、旧1K JSON及源码，不含大权重/NPZ。最终COMPLETE包可覆盖全部
小证据；服务器仍保留完整checkpoint及所有采样。无手动checksum文件。

单seed/10K是预算内趋势筛选，不等于显著性检验、反超保证或原论文ImageNet复现。
