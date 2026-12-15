# Original Top64 residual soft-ZCA, 1K→3K→5K with cosine alignment decay

单seed、小预算续训。只训练原始Top64组，复用已经验收的同进度baseline和SRA指标。
这是原始768维对称Top64软白化目标，不是“只在子空间计算损失”的变体。
没有不衰减Top64的3K/5K对照，因此本轮不能单独归因余弦衰减，也不预先断言“后期锁死”。
新结果尚未运行。无需联网、安装环境或手动SHA检验，不修改论文或旧实验。

## 上传、解压、提交一次

上传 `sra-top64-cosine-5k-upload-2026-10-25.tar.gz` 到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-top64-cosine-5k-upload-2026-10-25.tar.gz
bash scripts/places365_official_sit/submit_sra_top64_cosine_5k.sh
```

只提交一次。自动产生两个依赖顺序的Slurm作业，各使用一张A10040G、24h上限。
3K作业先续训再完成raw/EMA各10K评估，全部成功后5K作业才启动。
这不是两个GPU并行任务，第二作业显示Dependency等待正常。24h是单任务上限，不是实测耗时。

## 必须保留的输入和断点

```text
results/places365_sra_residual_ablation_1k_v1/top64/train/sra/latest.pt
results/places365_sra_residual_ablation_1k_v1/top64/train/sra/statistics.pt
results/places365_sra_continue_5k_v1/    # 已完成baseline/SRA的3K/5K JSON记录
```

还要保留上述旧实验的PROTOCOL、SUMMARY、训练日志/评估JSON和原来的嵌套full768、fastEMA控制记录。
启动前自动核验来源，不接受仅用final权重替换完整latest。latest必须同时包含raw、EMA、Adam、
sampler、Python/NumPy/Torch CPU/CUDA RNG和在线A/W/协方差统计，计数接1001/3001。
不重新拟合A/W，不重置EMA或warmup；3K评估消耗的随机数不影响5K继续训练。

Dataset: reuse `data/places365_geometry_pilot_spc64/` under the server project root;
do not download data or regenerate cached latents for this continuation.
数据与assets继续使用现有Places365 paired spc64缓存、官方ImageNet初始化、SD VAE、ADM
reference和Inception图。没有额外数据下载或VAE重编码。
训练seed0、split seed1729、40880训练行、micro8×32=global256、lr1e-4、clip1、AdamW/wd0、
FP32/mathSDPA/TF32-off均保持不变。教师EMA.99，student h2、teacher deep h10/shallow h2。
教师先逐图去空间均值，再ridge残差，最后Top64软ZCA；epsilon.05、统计EMA.95、每50步刷新，
768→1536→768 head和Smooth-L1 beta.05的原768维mean保持不变，不加patch权重或学生Q投影。
Top64是协方差特征方向而非原通道，不能直接解释为已证明滤除噪声或保留有用拓扑。

唯一新日程（全局optimizer update k）：

```text
lambda(k) = 0.1 * [1 + cos(pi*(k-1000)/4000)]   for 1000 <= k <= 5000
lambda(1000)=0.2; lambda(3000)=0.1; lambda(5000)=0
```

1K前200步原有warmup已经完成，不重跑。3K重排队后余弦日程不重启。
5K最后一次更新lambda=0，只反传FM，不为head施加零乘aux伪梯度；在线统计仍正常推进。
训练只留各阶段final、滚动latest和statistics，不每100步堆积大型文件。

## 输出、恢复和测试

新目录 `results/places365_sra_top64_cosine_5k_v1/step_3000/`、`step_5000/`。
每阶段保留完整final/raw+EMA、一个滚动latest、statistics和两套10K样本。旧/新权重和样本均不删除。
建议预留约20GiB额外空间含原子写入缓冲；不是个人quota检测。
服务器环境Python3.10.13/torch2.1.2/CUDA12.1，Linux glibc2.17、A100-SXM4-40GB。
固定所有RNG并使用确定性设置，但不声称跨torch/GPU平台bitwise一致。

| Result / action | Exact command | 状态 |
|---|---|---|
| 3K/5K raw、EMA FID/sFID/IS | `bash scripts/places365_official_sit/submit_sra_top64_cosine_5k.sh` | 待服务器运行 |
| 3K失败后单独续跑 | `sbatch --export=ALL,MILESTONE=3000,STAGE=all scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh` | 完整断点恢复 |
| 3K全部成功后单独恢复5K | `sbatch --export=ALL,MILESTONE=5000,STAGE=all scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh` | 不重启日程 |
| 最终只重新打包 | `sbatch --export=ALL,MILESTONE=5000,STAGE=collect scripts/places365_official_sit/slurm_sra_top64_cosine_5k.sh` | 不训练/采样 |
| 本地CPU测试 | `python -m unittest discover -s tests -p 'test_sra_top64_cosine_5k*.py' -v` | 不代替GPU/FID |

3K任务失败后5K依赖不会自动放行，不要重复提交总wrapper。查日志后先处理等待的旧依赖job，
再按表中单阶段命令恢复；程序不会擅自取消/重提作业。
评估仍为10K、seed42、Heun250、CFG1.5前三通道、cycle标签和同VAE/ADM。
SUMMARY按1000/3000/5000分别给同进度Top64−baseline和Top64−SRA，raw主比较、EMA补充，
不以5K方法对1Kbaseline。只有3K完成时标MILESTONE_3000_COMPLETE，不能当成整轮完成。

结束只下载最新、状态COMPLETE的一对文件：

```text
results/places365_sra_top64_cosine_5k_evidence_时间.tar.gz
results/places365_sra_top64_cosine_5k_evidence_LATEST.json
```

包内是新JSON/小statistics、旧控制JSON及源码，不含大模型和NPZ；大文件继续留服务器。
本轮是单seed/10K筛选，不是显著性结论或原论文完整复现。
