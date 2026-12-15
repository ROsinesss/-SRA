# 在线自身残差教师：h6 + capped teacher noise

这是独立新实验，不修改上一轮self_residual_pilot.py或results/places365_self_residual_v1。旧权重不会用于新训练初始化，也不恢复旧实验。仅有两项科学设置变化：学生h8→h6；教师随机低噪声→随学生时间截断。

## 固定设置

- 教师深层h10、浅层h2，学生h6；全部为零起始block输出。
- 当前代码x_t=(1-t)noise+t*data。因此噪声比例sigma_T=min(sigma_S,0.2)实现为t_T=max(t_S,0.8)。学生flow时间仍均匀[0,1]，辅助仍只在[0.1,0.3]，故辅助样本的教师时间固定0.8。其他训练样本也参与统计，t_S>0.8时t_T=t_S。这会改变全体统计的目标分布，不只改变辅助样本。
- 相同图/增强/噪声/实际CFG丢弃后的类别，教师时间不消耗随机数；移除的旧教师时间RNG原本也是独立流，因此不改变学生噪声/时间/标签随机流。
- 两层分别去空间均值→ridge残差R=C_d-C_s A→残差软白化→token L2归一化。学生MLP投影后cosine对齐；头初始化种子和形状不变。
- EMA教师0.99，统计EMA0.95。每optimizer step汇总全部microbatch的全部256token，更新ss/sd/dd；每50步重算A和解析RR及W。ridge=0.01*trace(ss)/768；W的特征值系数为[(1-0.05)lambda+(0.05+0.05)tau]^-1/2，tau=mean(lambda)，下限1e-12。当前step用先前统计变换，step末刷新。
- seed0、1000步、microbatch8×累积32、AdamW lr2e-5/weight_decay0、共同pretrained初始化。前200步关闭辅助但更新teacher/统计；201–500线性升至0.5。辅助全batch平均、区间外为0，不按激活比例放大。
- raw学生10K采样，seed42、Heun250、CFG1.5前三通道，ADM FID/sFID/IS；既有baseline/full指标校验后复用。上一轮h8和白化DINO可在本地验收时并列比较，不因它们缺失阻塞新任务。

## 环境与依赖

服务器离线，沿用mcr2diff环境（torch2.1.2、numpy1.26.3等）和现有完整项目。不安装依赖。需要同一paired cache data/places365_geometry_pilot_spc64、共同初始化pretrained/disploss_checkpoints/sit_b2_disploss.pt、results/places365_teacher_mechanism_serial_v1的原PROTOCOL及baseline/full训练权重/收据/评估指标、本地VAE与ADM reference/graph和现有whiten_full.py等模块。只加载生成模型教师，不加载DINO教师权重。统计只用训练split。

## 上传与运行

上传tar.gz到项目根目录，解压后：

```bash
sbatch scripts/places365_official_sit/slurm_self_residual_h6_cap.sh
```

单卡串行4步GPU smoke（独立_smoke目录，warm1/rise1/K1、强制学生t=.2实际走辅助反传）→正式1000步→10K采样评估→打包。24小时是作业上限，不是实测ETA。预留至少15GiB是保守建议，不代表脚本能检测个人quota。无任何自动清理。

正式目录results/places365_self_residual_h6_cap_v1，保存学生、EMA教师、投影头、统计量和latest完整恢复状态（含A/W、优化器、采样器和RNG）。每100步及首步保存；重提同一脚本可恢复，勿并行重复提交。GPU TF32跨硬件不保证逐bit一致。

下载：`results/places365_self_residual_h6_cap_v1_RESULTS.tar.gz`。SUMMARY中的新组名称为self_residual_h6_cap，附baseline/full及差值；包含统计量/日志/配置/源码，不含大模型与样本。

阶段命令：`python scripts/places365_official_sit/self_residual_h6_cap.py --stage precheck`，还支持smoke/train/eval/collect/all。没有新实验指标预设，实际结果待服务器运行。

本地测试：`python -m unittest discover -s tests -p test_self_residual_h6_cap.py`。

边界：h6与时间规则同时改变，不能单独归因层位。残差不是纯语义增量，软白化不保证单位方差或防坍缩；增加一次EMA教师前向，不是零额外前向成本。
