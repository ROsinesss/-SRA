# 自身深层残差教师：单 seed 探索

入口：`sbatch scripts/places365_official_sit/slurm_self_residual_teacher.sh`。

只新增一个1000步训练组，seed0、microbatch8×累积32、AdamW lr2e-5、权重衰减0、h8 MLP头均沿用serial训练。学生从共同预训练初始化开始，不从完成的baseline继续。教师是冻结的 `results/places365_teacher_mechanism_serial_v1/train/baseline/checkpoint_final.pt`，教师已有训练成本不包含在学生1000步内。不是在线EMA，也不是完整SRA复现。

代码时间为noise-to-data：教师t=0.9；学生正常均匀采样t，辅助项只作用于[0.1,0.3]。辅助系数0.5按整个microbatch平均，不按区间概率重新放大，故有效监督频率与全时段DINO不同。学生其余时段只做flow matching。教师/学生共享原图、增强、底层噪声和实际CFG dropout后的标签。共享噪声可能产生可利用的噪声关联，不将本实验解释为纯语义迁移。

教师h11（第12个block，输出头之前）及h2（第3个block）分别去每图空间均值。训练拟合集5840原图、固定噪声、条件标签上累计float64矩。先对h11完整768维ZCA白化，特征值下限最大值×1e-4。再用h2中心化特征ridge预测白化h11，ridge=1e-3×浅层协方差平均特征值。目标为白化h11减去该预测；不再白化残差。两矩阵均冻结、仅训练集拟合，不更新教师。条件校准统计也用于CFG空标签目标，这是固定变换的外推，不宣称空标签协方差同样白化。

保持原始FM与训练RNG流程，hook只读取dropout后的标签。记录常规flow/weighted_aux日志，保留fork/latest/final/projector及白化/回归矩阵。项目依赖沿用上一轮whiten_full和serial模块，不联网安装，不清理旧数据。仍需既有数据缓存、共同初始化、baseline/full训练与评估收据、VAE/ADM资源。旧prepare也会校验DINO资源，但新训练和统计不执行DINO前向、不以其特征为监督。

任务串行：两步真实GPU smoke（小训练拟合集）→正式统计→1000步训练→10K采样→FID/sFID/IS→打包。10K、seed42、Heun250、CFG1.5前三通道、raw权重匹配baseline/full。下载 `results/places365_self_residual_teacher_v1_RESULTS.tar.gz`，SUMMARY中的self_residual为新组。大权重与样本留服务器。

中断后原命令重提可恢复最新训练状态；配置或源码变化会拒绝旧结果。不要重复并行提交。24小时为任务时限而非实测耗时；新增教师前向使训练比上一轮更慢，需额外磁盘保存权重和样本。

本地测试：`python -m unittest discover -s tests -p test_self_residual_teacher.py`。独立GPU smoke是实际运行门槛，CPU测试不代表服务器CUDA验证。单seed/10K仅作方向探索，完整组合收益不能归因于某一个处理步骤。
