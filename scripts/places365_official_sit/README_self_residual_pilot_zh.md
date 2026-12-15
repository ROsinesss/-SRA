# 在线EMA自身残差教师：单seed1000步

新增一组，不改旧实验/论文，不删除权重，不需要联网安装。沿用mcr2diff环境（torch2.1.2、numpy1.26.3等）及上一轮脚本依赖。此包是现有项目的增量包，不是独立仓库。

## 实验定义

- 学生h8，第9个block。教师深层h10，第11个block/倒数第二个block。教师浅层默认h2，第3个block。所有编号从0开始。
- 教师由共同初始化模型复制并冻结梯度，每个optimizer step后EMA更新，decay=0.99。不是冻结最终baseline，也不是DINO教师。EMA学生参数包含embedding、所有blocks及输出头，投影头不进入教师。
- 同图、同增强、同噪声、同实际CFG-dropout类别。教师代码时间t均匀采自[0.8,0.95]（噪声比例0.05~0.20）。学生flow-loss时间仍均匀[0,1]，仅t∈[0.1,0.3]启用辅助项。
- 教师h2/h10先分别逐图减去256token空间均值。累计每个microbatch B×N全部token的ss、sd、dd乘积，按每个optimizer step的总token数归一化，然后EMA=0.95更新。首个step直接初始化统计，避免零偏置。
- 每50个optimizer steps（不是microsteps）重算A=(ss+ridge I)^-1 sd，ridge=0.01×trace(ss)/768。
- 按当前A解析算RR=dd-sd.T A-A.T sd+A.T ss A，避免混用不同回归坐标的残差协方差。
- R=center(h10)-center(h2)A，先残差化再软白化。W=[(1-alpha)RR+(alpha+epsilon)tau I]^-1/2，alpha=0.05，epsilon=0.05为相对值，tau=trace(RR)/768，下限1e-12。微小负特征值截断，明显非PSD报错。
- T=L2Normalize(RW)，冻结A/W和teacher梯度。学生沿用原MLP head，负cosine损失。当前step用上一轮统计得到的变换，step末更新统计并按K刷新。
- 前200步辅助项为0；201步系数0.5/300；500步达到0.5；之后保持。冷启动期间仍更新教师和统计。损失按全batch均值（区间外为0），不除以激活比例，因此其平均强度不同于全时间full。记录激活数量/实际系数。
- 共同pretrained初始化；seed0、1000步、microbatch8×累积32、AdamW lr2e-5/weight_decay0、float32+TF32。训练随机流保持：学生噪声、时间、label dropout和旧trainer一致，教师时间单独seed流。GPU不保证跨硬件bit一致。

## 已有文件

- data/places365_geometry_pilot_spc64（训练split与旧pilot相同，统计不使用heldout）；
- pretrained/disploss_checkpoints/sit_b2_disploss.pt；
- results/places365_teacher_mechanism_serial_v1：PROTOCOL、baseline/full完整训练收据和权重、原路径eval DONE/指标；
- 既有采样用本地VAE、ADM reference/graph和项目源码。对旧来源做一致性检查，但不加载DINO权重或计算DINO目标。

## 提交

在项目根目录解压后：

```bash
sbatch scripts/places365_official_sit/slurm_self_residual_pilot.sh
```

一个A10040G任务串行：4步GPU smoke（warm1/rise1/K1，强制学生t=.2以实际执行辅助路径）→正式1000步→10K采样→FID/sFID/IS→打包。smoke单独目录，不污染正式统计或权重。24小时是作业上限，不是已测运行时间。

正式训练保留latest.pt（学生/投影/optimizer/teacher/全部EMA统计与A/W/RNG/采样器状态）、checkpoint_final.pt、teacher_final.pt、projector_final.pt、statistics_final.pt。latest每100步及首步保存，可重新提交恢复。预留至少15GiB较稳妥（模型/优化器/样本），实际取决于文件格式；脚本不清理旧文件。不要重复并行提交。

最终用raw student，10K、seed42、Heun250、CFG1.5前三通道，与旧baseline/full完全匹配。只新训练一组，参考组复用且先校验。EMA teacher不作为最终采样模型。

下载：`results/places365_self_residual_v1_RESULTS.tar.gz`。SUMMARY包含三组指标和差值；包含日志、统计矩阵、协议及源码，不包含大型模型或生成样本。全部大文件留服务器。

单独阶段：`python scripts/places365_official_sit/self_residual_pilot.py --stage precheck`，也支持train/eval/collect。`STAGE=eval sbatch --export=ALL scripts/places365_official_sit/slurm_self_residual_pilot.sh`可只评估。

本地测试：`python -m unittest discover -s tests -p test_self_residual_pilot.py`。

这是完整组合的方向性试验，不是SRA复现或因果消融。单seed/10K，不能宣称显著。h2线性残差不是信息论“纯增量”，软白化也不保证识别拓扑通道。白化、残差化、教师来源、辅助时间选择同时改变，若结果好再做拆解。
