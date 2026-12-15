# 教师可读方向与速度敏感方向的重合

现有 baseline/late 的 layer 8，t=.5/.9，conditional/null，共8个单元。
只测固定模型，不训练、不清理、不计算新 FID。此处求导是测量输出敏感性，不是梯度修正规则。

## 上传运行

将 places365-teacher-velocity-overlap-upload-2026-10-11.tar.gz 上传项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-teacher-velocity-overlap-upload-2026-10-11.tar.gz
sbatch scripts/places365_official_sit/slurm_teacher_velocity_overlap.sh
```

默认一张 A100 40G、batch2，顺序跑8单元，单元完成后可续跑。
24h 是资源申请上限，未测定完整运行时间；每200图打印进度，每单元打印用时。
中断重新提交同一命令。每单元内部尚未完成的部分会重新计算。

可选预检（不需要 GPU）：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/teacher_velocity_overlap.py --stage precheck
```

可选独立 smoke：

```bash
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_teacher_velocity_overlap.sh
```

## 输入

必须保留：

- 上轮 results/places365_intervention_calibration_v1/PROTOCOL.json。
- 其 cells/ 中 baseline/late × t0.5/t0.9 × conditional/unconditional 的8个
  `*_rank64.json` 和对应 `*_rank64.DONE.json`，里面包含教师子空间。
- 协议记录的 baseline/late checkpoint_final.pt 与 metadata.json。
- data/places365_geometry_pilot_spc64 完整缓存与元数据。
- 之前的项目 Python 源码和已配置好的离线 mcr2diff 环境。

不重新加载 DINO 模型，不重新提取教师特征。无需 early/dual 权重或优化器文件。
程序内部核验来源和续跑状态，不生成需要用户手动校验的哈希侧文件。

## 估计量及解释

教师基 Q_T 直接采用上轮类别中心化 ridge 读出矩阵的前16/32/64个方向。
速度敏感基 Q_V 采用 layer8 输出到最终速度输出的局部 Jacobian：

    g = J^T z
    C = mean_images,probes sum_tokens g_p g_p^T

z 为4个固定种子的 Rademacher 输出探针，每图按 sqrt(输出元素数) 归一化。
因此 E[zz^T]=I/output_dim。估计的是速度输出的通道敏感度，不是 flow loss 梯度。
只计算 velocity channels，不把 sigma 等其他输出算入。模型参数冻结，block8
输出 detach 后成为求导叶节点，仅反向穿过后续网络。层号是0-based blocks[8]。

这里的通道度量对应：各 token 可以独立扰动，而各 token 共用同一个通道子空间。
它不是所有 token 同方向同步变化的度量，也不是上一轮按实际残差删除投影的精确等价物。
结果应与上一轮一起解释，而不是期待敏感排序必须完全相同。

拟合 C 使用原训练拟合集每类前4图，共1460张；教师方向使用的原5840张拟合集包含它们。
保留测试图365张仅用于评价固定子空间能覆盖多少输出敏感度，不用于选方向。
每类4张交错分为两个拟合半集，额外报告敏感方向的分半稳定性和特征值间隔。
smoke 只用前4类、16拟合图/4测试图及t=.5，不能用来判断真实子空间稳定性。

## 输出指标

1. 重合度 `||Q_T^T Q_V||_F^2/k` 与所有主夹角。相同子空间重合度1，正交0。
2. 随机同维子空间期望 k/768（约2.08%、4.17%、8.33%），以及32个随机基的范围。
3. 保留测试集上，教师/速度/随机子空间各自覆盖的 Jacobian 能量 `tr(Q^T C_test Q)/tr(C_test)`。
4. 两个拟合半集的速度子空间稳定性、eigengap、完整谱和协方差矩阵。

如果速度基在独立测试图上也不比随机基敏感，或者分半稳定性低，就不能用低重合度
声称教师内容与生成计算脱离。随机范围不是图像/训练置信区间。
当前每图4个输出探针属于探索性估计，尚未做独立探针流重复验证。分半稳定性同时包含
图像差异与探针 Monte Carlo 误差。若稳定性差或方法差异很小，应先对固定小面板增加
探针数检查收敛，再作机制解释。
只比较每个模型内部的重合度及能量，再比较 baseline/late 的指标变化。
不直接把两模型隐藏坐标中的基向量相减，也不把差异直接归因为唯一训练机制。

速度敏感不等于预测有益，也不等于完整采样依赖；此轮不做 CFG 合成、不生成新图片。
教师基只代表固定线性读出的敏感方向，不是全部教师信息。

## 下载

成功后只下载：

```text
results/places365_teacher_velocity_overlap_v1_RESULTS.tar.gz
```

包含8单元、24行rank汇总、来源协议/环境/源码，以及通道协方差NPZ，方便本地复算。
协方差矩阵未压缩总量约151MB，归档实际大小以运行为准；没有模型 checkpoint 或图片。
旧结果和权重全部保留。

依赖现有 requirements.txt 与离线环境，服务器已知torch2.1.2。本次关闭TF32以减少
微小导数测量的数值误差，教师方向仍为旧实验保存的方向。本地验证命令：

```bash
python -m unittest tests.test_teacher_velocity_overlap -v
```
