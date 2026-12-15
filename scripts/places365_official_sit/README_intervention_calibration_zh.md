# 教师方向干预强度校准

沿用已完成 late_function 实验的服务器项目和离线 mcr2diff 环境。本包为增量上传。
只读 baseline/late 现有权重，不训练、不下载依赖、不清理权重、不计算新 FID。

## 上传并提交

将 places365-intervention-calibration-upload-2026-10-11.tar.gz 放到项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-intervention-calibration-upload-2026-10-11.tar.gz
sbatch scripts/places365_official_sit/slurm_intervention_calibration.sh
```

一张 A100 40G 顺序完成。24 小时是 Slurm 申请上限，实际耗时以日志为准。
每组打印用时；中断后重新提交相同命令即可。已完成的 rank 单元会验证并跳过。

可选登录节点预检查：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/calibrate_teacher_intervention.py --stage precheck
```

可选真实数据 smoke（独立目录，不作研究结果）：

```bash
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_intervention_calibration.sh
```

## 测什么

- 模型：baseline、late，精确复用上一轮核对过的 raw 权重。
- 干预：blocks[8] 输出（0-based，沿用项目 layer 8 名称）。同时观察 layer 11。
- 子空间宽度 rank：16、32、64。同一拟合结果的前 k 个奇异方向，严格嵌套。
- 削弱比例：10%、25%、50%、100%。每次从未扰动的模型 forward 开始，不累加。
- 时间：t=.5 中等噪声、t=.9 低噪声。约定 x_t=(1-t)*noise+t*clean。
- 条件：conditional 与 unconditional，均保留离线类别中心化。
- 随机对照：每个 rank、每个剂量有三个固定随机子空间，逐图匹配实际 L2 扰动幅度。
- 正式拟合 5840 张，测试 365 张，与上轮相同原图及固定噪声，不增加训练 seed。

共 24 个结果单元，每个含四档剂量与随机对照，汇总表 96 行。
100% 仅表示删除选中 rank 子空间内的类别中心化投影，不是删除全部教师信息。
强剂量可能把表示推离训练分布，必须与同幅随机干预一起解释。

读出和子空间只用未干预拟合集拟合，不在测试集选 rank 或重拟合。
三随机子空间沿用固定种子 7001/7002/7003，各 rank 分别构造随机正交基。
目标子空间在 rank 间嵌套；随机基不承诺嵌套。

## 新增校准指标

除逐图速度误差、目标减随机误差、输出变化和 layer 11 传播外，增加：

1. 教师读出总 MSE 相对增幅。
2. 相对类别均值预测，未干预 probe 原有多少可预测收益。
3. 削弱后损失了上述收益的多少：误差增量 / (类别均值误差 - 原 probe 误差)。
   分母不为正时输出 null；比例可以小于零或大于一，不裁剪，也不是信息丢失百分比。
4. 实际隐藏状态相对扰动的中位数、95 分位数、最大值和超过 5% 的样本比例。

只有看到读出受到足够影响，才适合讨论“轻扰动是否太弱”。速度输出改变表示敏感性，
速度 MSE 上升表示局部预测损害；都不等于完整采样质量下降。强干预损害也不自动证明
教师语义是必要的。每层固定读出下降不等于全部信息消失。
逐图 bootstrap 区间仅描述固定 checkpoint 和噪声，不是多训练 seed 不确定性。

## 输入和输出

保留上一轮 results/places365_late_function_v1/PROTOCOL.json（不需要旧 cells 文件），
以及其中记录的 baseline/late checkpoint_final.pt 和 metadata.json。
保留 data/places365_geometry_pilot_spc64、pretrained/dinov2 本地代码与权重、已安装项目源码。
不要求 early/dual/repa/repa_linear 的权重存在，不要求优化器或 projector 文件。
程序内部核对输入和完成状态，不生成用户需要手动校验的哈希文件。

运行结束只下载：

```text
results/places365_intervention_calibration_v1_RESULTS.tar.gz
```

包内为协议、环境、逐图结果、SUMMARY.json、summary.csv、相关源码与说明，不含大权重。
输出目录独立于上一轮，旧结果和模型不变。

本地小模型测试：

```bash
python -m unittest tests.test_intervention_calibration -v
```

依赖项目现有 requirements.txt 及已跑通的离线环境。服务器已知 torch 2.1.2，
numpy 1.26.3、timm 1.0.27；本包不安装软件。TF32 沿用旧实验，记录实际版本和 CPU 线程数。
