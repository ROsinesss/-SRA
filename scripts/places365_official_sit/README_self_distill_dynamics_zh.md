# 三组自身教师实验的训练动力学修订

本包是现有项目上的增量代码。三组旧源码和结果完整保留；新实验从原共享预训练初始化重新开始，不接续旧组的1000步末态。

## 共同目标与三个组

经确认，三组都改用同一个目标管线：低噪声教师 h10/h2 → 分别去空间均值 → 岭回归剥离 h2 → 残差 R → 软白化。SRA 衍生组已经改变原 SRA 的 h7/raw-token 目标，不应称为原版 SRA 复现。

| arm | 学生层（零起始） | 投影头 | 对齐损失 | 满权系数 |
|---|---:|---|---|---:|
| sra_h2 | h2 | 768→1536→768，SiLU，原 SRA head | Smooth-L1 beta=.05 | .2 |
| residual_h8 | h8 | 既有 REPA MLP | 1−cosine | .5 |
| residual_h6 | h6 | 既有 REPA MLP | 1−cosine | .5 |

这三组用于检验修订组合是否有效。与旧版同时改变多个因素，不能把差异单独归因于某一个改动。

## 训练细节

1. 教师从完成预训练权重加载的学生复制，不复用最终评估用的慢 EMA。每个 optimizer step 更新学生后，以 `min(.999,(1+step)/(10+step))` 更新教师；step 从1开始，首步 beta=2/11，第1000步 beta≈.99109。教师不求梯度，始终 eval。
2. 1000步预算内，系数按 `lambda_max*min(step/200,1)` 线性升权。仅第1步为采集协方差将实际辅助项置零，之后使用已有统计；第200步满权。没有额外200步关闭期。各组都记录计划/实际系数和 EMA beta。
3. 同一干净 latent、同一随机高斯噪声、同一实际 CFG dropped label。本文档用 sigma 表示“噪声时间”，代码用 t 表示“数据时间”：sigma=1−t。教师 sigma_T=.1*sigma_S，所以代码 `t_T=.9+.1*t_S`；门控 sigma_S>.25，所以代码 t_S<.75。sigma=.25的边界不回传辅助梯度。
4. 每张图分别去空间均值。用每个 optimizer step 所有32个 microbatch 的 B×N tokens，聚合 ss/sd/dd 二阶矩后更新统计 EMA（.95）。先解 `A=(Sigma_ss+ridge*I)^(-1)Sigma_sd`，ridge=.01×mean(diag(Sigma_ss))。再用同一份 joint moments 计算 `Sigma_RR=dd−sd.T@A−A.T@sd+A.T@ss@A`。这避免把不同 A 下的残差协方差混起来。
5. `W=(Sigma_RR+.05*I)^(-1/2)`，epsilon=.05是绝对值，不再沿用旧版相对 trace 缩放与额外 shrinkage。先减残差后软白化。step1结束首次拟合，然后每50步刷新 A/W；当前step使用之前已完成的变换。无每token L2归一化；余弦损失内部归一化使用eps=1e-6。
6. 在白化前计算 `w=clamp(norm(R)/(spatial_mean(norm(R))+1e-6),0,2)`，不计梯度。以 `mean_{batch,patch}(mask*w*patch_loss)` 归约，不按活跃图数或权重和重归一化。零残差patch权重为0。SRA衍生组先对Smooth-L1沿channel取均值，然后同样加权。
7. baseline配置保持 seed0、1000steps、microbatch8×accum32、AdamW lr2e-5/weight_decay0、FP32/TF32、raw student。最终10K samples、seed42、Heun250、CFG1.5 first3channels，测FID/sFID/IS，自动比较已有baseline与DINO full。

带epsilon的软白化不保证严格等方差：目标协方差的特征值为 v/(v+.05)，小方差方向被限制。岭回归残差也不保证完全正交或只含语义拓扑；能量权重不是前景分割。它们是否改善生成须由新结果判断。

## 离线上传与提交

服务器需要现有 baseline/full 完整训练/评估证据、共享预训练权重、配对缓存及旧脚本。包内无需下载任何模型或安装依赖。现有环境 torch2.1.2、numpy1.26.3 等沿用；不启用严格GPU确定性模式，保留baseline的数值配置。

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-self-dynamics-v2-upload-2026-10-15.tar.gz
sbatch scripts/places365_official_sit/slurm_self_distill_dynamics.sh
```

一个 A100 40G 作业内串行运行三组。先完成三个独立4-step GPU smoke，再分别正式训练/10K评估/收集，最后生成统一结果包。失败后重提可从独立latest.pt恢复。所有权重留存，不删除旧文件。

若只跑某个组，提交时可设置 `ARMS=residual_h6`；这种情况下只会生成该组结果包，不生成三组汇总包。正式默认是全部三组。

```bash
sbatch --export=ALL,ARMS=residual_h6 scripts/places365_official_sit/slurm_self_distill_dynamics.sh
```

结果与命令对应：

| 输出 | 命令/条件 |
|---|---|
| 前检 | python scripts/places365_official_sit/run_self_distill_dynamics.py --arm sra_h2 --stage precheck |
| 单组1000步及FID/sFID/IS | 同脚本 --arm sra_h2（或residual_h8/residual_h6）--stage all |
| 三组汇总 | 同脚本 --stage aggregate，要求三个正式组全部完成 |
| 下载包 | results/places365_self_dynamics_v2_RESULTS.tar.gz |

每组各有独立目录 `results/places365_self_dynamics_v2_<arm>`，smoke另加 `_smoke`。只保存一个latest恢复点及最终student/teacher/projector/statistics，不保存所有中间大权重。恢复状态包含optimizer、所有RNG、采样位置、教师步数和协方差统计。输出包含日志、来源、评估和小统计矩阵，不含大checkpoint/采样数组。

旧SRA训练耗时约20分钟，仅供计算参考；本版增加在线协方差，三组总墙钟时间和评估耗时须服务器测量。Slurm预留24小时。最终FID是10K单seed探索结果，非50K或多seed验证。
