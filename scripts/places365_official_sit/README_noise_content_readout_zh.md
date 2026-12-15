# A+B1：按噪声阶段的内容读出与预测修正

仅分析已保留的 baseline/full 最终 raw 权重。不训练主干、不修改权重、不采样、不删除任何旧数据。诊断 ridge 探针会拟合参数，但不是生成模型训练。不需要服务器联网或安装新依赖。

## 上传与提交

把 `places365-noise-content-upload-2026-10-13.tar.gz` 上传到项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-noise-content-upload-2026-10-13.tar.gz
sbatch scripts/places365_official_sit/slurm_noise_content_readout.sh
```

同一个 Slurm job 先跑真实小样本 GPU smoke，再跑正式 A+B1。默认24小时是作业上限，不是已测运行耗时。沿用 mcr2diff 环境，直接调用环境 Python，不依赖 conda activate。每完成一个单元记录回执，中断后重新 sbatch 可跳过已完成单元；输入或源文件变化会停止，不能混用旧结果。

## 已有输入

- `results/places365_teacher_mechanism_serial_v1/PROTOCOL.json`
- 其中 `train/baseline`、`train/full` 内的 `checkpoint_final.pt`、`metadata.json`、`TRAIN_DONE.json`。
- `data/places365_geometry_pilot_spc64` 成对缓存。
- `pretrained/dinov2` 离线源码及 `pretrained/dinov2_vitb14_pretrain.pth`。
- 前轮已有 Python 依赖脚本。上传包只添加本轮新文件，不覆盖签名保护的旧脚本。

不需要其他三个模型或中间训练权重。内部身份检查自动运行，用户无需手工 sha256 验证。

## 实验 A

baseline/full × t=.1/.5/.9（高/中/低噪声）× conditional/unconditional × h8/h11（零起算，第9/12个block）。VAE输入为额外的低容量参考，不是信息上限。

复用原串行实验的5840张拟合图与1460张留出图，原图与翻转不跨集合。教师均值为每个patch先L2归一化、再在完整patch图上取均值，即 mean(normalize(token))；不等于原mean训练臂的原始token均值目标，不能混称精确目标重建。空间关系使用固定4×4采样位置的120个非对角余弦相似度。该稀疏网格不能代表全部细节或完整分辨率空间结构。

冻结主干，新拟合共享线性ridge，固定系数1，不用测试集选超参数。空间分数测量从线性恢复的教师patch计算关系图的误差，不是直接学习关系损失，更不是全部可用信息。均值用单独的图像均值读出器。隐藏和目标都使用拟合集类/位置均值中心化；即使空条件分支也使用真实类别做分析，不能当成可部署预测器。

对照：拟合集同类整图轮换目标、测试同类错图目标、拟合集类-位置关系模板、只靠位置距离的模板。空间和均值每个指标先在图内平均，再按图像bootstrap。均值MSE与关系MSE尺度不同，不能直接比较大小。

## 实验 B1

两个模型对同一原图/噪声/类别做配对预测，噪声stream=0/1/2。记录逐图逐噪声baseline/full MSE、benefit=baseline MSE−full MSE，以及恒等分解：benefit=−2〈baseline误差,预测变化〉−预测变化平方。正benefit表示这一插值任务的误差减少，不代表FID改善。

主区间在三次噪声内先逐图平均，再按图像bootstrap，不把噪声复本当独立图片。另报告收益为正的图像比例和三次都为正的比例。有条件和空条件分别分析。CFG=1.5且只引导前三通道（第四通道保留有条件预测），与已有采样设置一致；仅记录合成输出变化，不报告CFG对训练速度目标的“质量MSE”。这些不是实际采样轨迹。

汇总还提供同图baseline−full读出误差差值，以及与速度benefit的探索性相关。相关可能受图像难度等影响，不是信息使用或因果中介证据。不会根据这些相关自动选择实验窗口。

## 下载

正常结束会打印：

`results/places365_noise_content_v1_RESULTS.tar.gz`

只下载这个正式结果包。smoke包不必下载。不包含模型、大特征缓存或生成样本。包含协议、运行环境、逐图分数、逐图逐噪声误差、汇总和运行源码，便于本地复算。原权重全部保留。

## 测试与环境

沿用服务器已可用环境（Python3.10.13、torch2.1.2、torchvision0.16.2、numpy1.26.3、timm1.0.27）。不提供pip升级命令。每次记录实际版本、CUDA和GPU；TF32关闭，固定随机流，不承诺跨硬件逐位一致。

```bash
python -m unittest discover -s tests -p test_noise_content_readout.py -v
```

本地真实小型DiT CPU测试不能代替服务器DINO/大权重GPU smoke。区间只覆盖当前检查点和图像面板，不覆盖训练seed差异。A+B1不识别完整因果链，不自动选择新教师、训练时间窗口或生成方法。
