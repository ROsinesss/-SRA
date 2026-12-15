# Top64：只在保留子空间计算学生对齐损失

仅新增一个单seed/1000步训练，与已完成Top64比较。不改论文、旧代码或旧结果。
目的：保持教师目标和投影头不变，只取消学生辅助输出的零空间惩罚。
新生成指标尚未产生，不承诺FID改善。

## 上传、解压、提交一次

将 `sra-top64-subspace-upload-2026-10-22.tar.gz` 上传至服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-top64-subspace-upload-2026-10-22.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_top64_subspace.sh
```

一个A10040G作业内：严格核验旧Top64及上下文对照→真实GPU smoke及VAE解码→
仅新组1K训练→raw/EMA各10K生成与ADM评估→打包。无需联网、装库或手动哈希检查。
旧Top64不重训、不重新采样，缺失/不匹配即停止，无猜测或自动替换。

## 唯一的学习目标改动

教师仍为h10/h2逐图空间中心化、在线岭残差、Top64对称软ZCA：

```text
R = Cd - Cs A
T768 = R W_top64
Q = U64 U64.T
旧：SmoothL1(P(h2), T768, beta=.05, reduction=mean)
新：SmoothL1(P(h2) Q, T768, beta=.05, reduction=mean)
```

Q与教师W采用同一上一已完成统计刷新，整个global batch固定；只投影学生辅助输出，
不投影速度输出、主干隐藏状态或教师目标。投影操作保留学生梯度，Q/teacher无梯度。
Q是子空间投影，不是白化矩阵W；不能把学生也乘W当成同一个实验。

投影头保持官方768→1536→768，输出仍768维，Smooth-L1仍在B×N×768所有元素上取mean。
不改为64维mean，不乘12，不改beta或lambda，不额外归一化，也不使用紧凑PCA坐标。
因此避免直接64维输出遇到的任意特征向量符号/坐标问题；实际保留子空间随EMA变化仍是原设计的一部分。
首步统计未ready且lambda=0，只反传FM并收集第一次统计，不学习未建立的Q/target。

## 其余匹配协议

- Dataset: Places365 spc64 paired cache，23,360 originals/46,720 variants；
  原图级split seed1729，train40,880/valid5,840行。无新数据下载。
- 同ImageNet预训练SiT-B/2起点，365类表、null复制、head seed12345及136状态teacher同步。
  新组从同一起点独立微调1K，不从已完成Top64继续训练，也不是随机初始化主干。
- seed0，1000次optimizer更新；global256=micro8×32，AdamW lr1e-4，clip1，其余不变。
- 学生h2，教师同一次低噪声前向取h10/h2；共享clean、Gaussian noise、实际CFG-drop标签和RNG顺序。
  teacher sigma=clamp(student sigma−0.2U,0,1)。
- teacher EMA0.99；lambda(k)=0.2*min((k−1)/199,1)，首步FM-only，第200步达到0.2。
- 全global-batch teacher tokens的ss/sd/dd EMA0.95，ridge=.01*trace(ss)/768；
  残差最大64个特征值增益(lambda+.05)^−1/2，其余0。
- 第1步及每50步刷新，当前loss使用上一完成A/W/Q；所有断点保存Q及统计、Adam、RNG、sampler。
- FP32、TF32关、math SDPA；无新增门控、Patch权重、固定50K教师或投影预拟合。
- raw主要、EMA补充，各10K；sample seed42、Heun250、CFG1.5前三通道、cycle标签、同VAE/ADM输入。

已有Top64 raw FID20.616600、EMA19.011489仅作已验收对照，新组尚无指标。
raw对raw、EMA对EMA，不跨权重或旧协议混比。

## 所需服务器现有输入

```text
pretrained/disploss_checkpoints/sit_b2_disploss.pt
data/places365_geometry_pilot_spc64/
pretrained/sd-vae-ft-ema/
data/adm/places365_val256_adm_reference.npz
data/adm/classify_image_graph_def.pb
results/places365_sra_fast_ema_1k_v1/             # 旧baseline/SRA JSON链
results/places365_sra_residual_target_1k_v1/     # full768 JSON及statistics.pt
results/places365_sra_residual_ablation_1k_v1/   # master及Top64 JSON、Top64 statistics.pt
```

沿用前一轮63份源码依赖，不覆盖。门禁校验当前旧配置、环境、输入、初始化、Top64
完整日志/评估/汇总及已验证上下文。旧大checkpoint和NPZ不参与新组，仅读它们的历史JSON链接。
旧master含不白化结果，但本轮只复用其中已核验的Top64及baseline/SRA/full768八套指标，
不把未在本门禁重验的不白化组当作新的已验证比较。

## 输出、运行命令和存储

| Output / result | Command | 当前状态 |
|---|---|---|
| 新raw/EMA FID、sFID、IS及相对Top64差值 | `sbatch scripts/places365_official_sit/slurm_sra_top64_subspace.sh` | 待服务器运行 |
| 仅检查离线输入和旧对照 | `STAGE=precheck sbatch --export=ALL scripts/places365_official_sit/slurm_sra_top64_subspace.sh` | 不训练 |
| 完成后仅重新打包 | `STAGE=collect sbatch --export=ALL scripts/places365_official_sit/slurm_sra_top64_subspace.sh` | 不训练、不采样 |
| 本地测试 | `python -m unittest discover -s tests -p 'test_sra_top64_subspace*.py' -v` | 小模型/边界，不是FID复现 |

输出新目录 `results/places365_sra_top64_subspace_1k_v1/`，内部`train/sra`为兼容旧评估器槽名，
metadata清楚记录subspace-only，不覆盖SRA或Top64旧目录。summary汇总8套旧结果及2套新结果，
主要比较new−Top64，同时保留baseline/full768/SRA上下文、三种目标统计和新Q几何回执。

保留final(raw/EMA)、一个滚动latest（含Adam/RNG/sampler/A/W/Q）、statistics和两套采样。
不堆积中间大模型、不自动删除。建议预留约15GiB含临时写入；不是个人quota检查。
Slurm申请24h只是上限，不是实测耗时；失败重提同一命令可按匹配断点恢复，采样沿用旧attempt策略。

只下载最终两个文件：

```text
results/places365_sra_top64_subspace_evidence_时间.tar.gz
results/places365_sra_top64_subspace_evidence_LATEST.json
```

包内为新日志、指标、A/W/Q、旧JSON/统计及源码，不含大模型和图片。
环境沿用服务器Python3.10.13/torch2.1.2/CUDA12.1，requirements只记录，不要求安装。

## 解释边界

此实验检验取消辅助输出零空间约束的整体影响，不自动证明64维内容是拓扑或生成所需知识。
Smooth-L1不具一般旋转不变性，不能把旧损失严格分成两个互不相干的部分。
移除零空间依赖也会改变辅助梯度大小/方向；本轮不另做梯度强度匹配。
这是单seed/1K/10K筛选，raw与EMA均须报告，不承诺统计显著、收敛加速或FID收益。
