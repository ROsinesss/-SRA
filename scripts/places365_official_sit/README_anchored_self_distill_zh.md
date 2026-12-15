# 50K baseline 的冻结教师 / 静态残差 ZCA 验证

本轮三个组从同一个纯去噪 baseline 的 raw model 和 backbone Adam 状态分支，默认各续训2000步。用户已确认同时冻结教师与A/W，并保留残差目标的SRA衍生组。

| 组 | 学生 | 教师目标 | 辅助项 |
|---|---|---|---|
| baseline | 同一50K模型 | 无 | 纯去噪 |
| sra_residual_h2 | h2，SRA两层head | 固定h10相对h2的残差，经固定ZCA | Smooth-L1 beta=.05，满权.2 |
| residual_h6 | h6，既有REPA head | 与上组完全相同 | 1−cosine，满权.5 |

h6沿用上一轮两个残差组中FID较好的层位；这里不做新的layer sweep。SRA衍生组已改变原始SRA目标及教师更新方式，不能称为原版SRA复现。

## 起点与数据

固定使用服务器盘点曾记录保留的：

`results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`

来源在2026-10-06存储盘点中标为KEEP_TRAJECTORY；本地无法保证今天服务器仍保留它。脚本会检查文件存在、内部step=50000、纯baseline条件、model/opt与训练metadata。缺失时直接停止，不静默替换为预训练模型或70K final。

使用它原来的完整训练缓存 `data/places365_train_latents_official_hflip`，不换成最近1000步实验的spc64子集。恢复backbone Adam矩和超参数，新head添加独立param group。若原checkpoint同时保存RNG和sampler，则恢复；旧checkpoint缺少完整轨迹状态时，三组共同使用fork seed0重新建立采样顺序，并在metadata标明，不宣称原轨迹逐步精确续接。

所有组严格加载已有365类模型，不重新初始化类别embedding。续训后global step=52000，只有本轮新baseline才是主要比较对象。不能拿之前1000步子集baseline的FID25.365直接判断本轮提升。

## 一次性拟合与冻结

- 从raw50K模型复制教师，eval且不求梯度，整个短实验不更新EMA。固定教师与固定A/W一起保证教学映射没有参数漂移；输入图像/噪声/时间仍按每个训练样本变化。
- 用独立seed9001在训练集随机无放回选3200个缓存行，100个batch×32张，仅前向。空间token统计相关，不能把B×N看成独立图像数。CFG标签以独立随机流按.1概率变为unconditional，与原训练分布相容。校准student代码t采样于[0,.75)，teacher代码t在[.9,.975)，匹配训练中实际受辅助指导的时间区间。
- 每图空间中心化h2/h10，FP64精确累加此面板的ss/sd/dd，总计通常819200个tokens；不是全训练集或总体的精确协方差。
- A=(ss+ridge I)^(-1)sd，ridge=.01×mean(diag(ss))；由同一joint moments计算Cov(R)=dd−sd.T A−A.T sd+A.T ss A。
- W=V diag((eigenvalue+.05)^(-1/2)) V.T，为对称ZCA。A/W只拟合一次，保存在共享目录的anchor.pt；续训没有eigh、SVD或在线covariance更新。
- 白化前残差能量权重clamp(norm(R)/(mean_space(norm(R))+1e-6),0,2)，detach。无显式token归一化，保留完整B×N分母。
- 同一clean/noise/实际CFG标签，teacher代码时间=.9+.1×student代码时间，gate student代码时间<.75。对齐系数前200步线性升权，与最近实验相同。

旧版已经使用对称ZCA。V列符号改变会在V D V.T中抵消，同一特征值子空间内部的正交基旋转也不改变ZCA。因此无需再逐列“符号锁定”，本实验也不把失败归因于已确认的sign-flip bug。静态方案检验的是冻结教学映射这项选择。

加epsilon后的输出协方差特征值为v/(v+.05)，不是严格等方差。回归残差是否为语义拓扑、能量权重是否对应前景，都仍待验证。旧试验也已经使用预训练主干，并非Step0随机主干训练。

## 离线运行

只上传增量压缩包，不需要新教师下载或安装依赖。沿用现有mcr2diff环境与VAE/ADM评估资产。FP32/TF32与原baseline相同；不保证GPU逐位确定性。

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-anchored-mid50k-upload-2026-10-16.tar.gz
sbatch scripts/places365_official_sit/slurm_anchored_self_distill.sh
```

一个A10040G作业内：前检 → 三组独立4步smoke（独立小校准）→ 正式100batch校准一次 → 三组各2000步训练/10K评估 → 一个汇总结果包。不清理旧实验文件，保存全部最终学生、辅助head和latest恢复状态。教师就是保留的原50K checkpoint，额外记录其不变性，不重复保存三份大教师文件。

最终raw-student评估：10K、seed42、Heun250、CFG1.5 first3channels，FID/sFID/IS。基线也重新续训和评估。

| 输出 | 命令 |
|---|---|
| 检查成熟起点与完整数据 | python scripts/places365_official_sit/run_anchored_self_distill.py --stage precheck |
| 只拟合正式静态变换 | 同脚本 --stage calibrate |
| 某组训练与评估 | 同脚本 --arm baseline（或sra_residual_h2/residual_h6）--stage all |
| 三组汇总 | 同脚本 --stage collect |

共享目录：`results/places365_anchored_mid50k_v1_2k`；分支目录在该前缀后加`_<arm>`，smoke另加`_smoke`。失败后重提可恢复latest。每100步覆盖一个恢复点，不保存每个中间大权重。训练开始/结束检查冻结教师和A/W的tensor摘要一致。

完成后只下载：`results/places365_anchored_mid50k_v1_2k_RESULTS.tar.gz`。内含拟合矩阵、面板行号、冻结验证、日志、指标和代码，不含大型权重/采样数组。

当前只有本地CPU验证；A100 smoke、存储可用性和真实运行时间需服务器确认。此单seed短程实验只回答成熟baseline处静态自身残差目标是否有用，不能同时分离成熟起点、完整数据、冻结教师、冻结算子的各自贡献。
