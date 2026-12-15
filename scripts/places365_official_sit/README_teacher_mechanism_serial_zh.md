# 教师机制三步串行实验（v1）

内部探索实验，不是投稿包。不改论文，不改旧实验，不联网，不删除权重或采样文件。

## 做什么

1. **输出头对照**：用已有 baseline / late 权重，在 t=0.5/0.9、条件/无条件下，测实际 h8、实际 h11、h8 后跳过 blocks9–11 的局部速度 Jacobian。最后一种仍包含真实 final LayerNorm、AdaLN 和线性头。只在相同 h8 坐标内比较子空间，不能把不同层的方向直接当作同一种坐标。跳过尾部是分布外结构对照，不能当成可用的生成模型，也不能单凭重合证明输出头解释了全部现象。
2. **停止指导**：完整教师在第500步保存主干、投影头、AdamW、采样器和全部 RNG。完整教师继续到1000步，停止组从同一个500步快照仅用 flow loss 走到1000步。停止组不重置学习率/优化器。训练停止组时投影头仍在优化器参数组中但不更新。
3. **内容拆分**：baseline、完整教师、图像内 patch 平均、图像内 patch 位置随机打乱，各自从同一个 ImageNet 预训练初始化训练1000步。完整教师复用于第2步。随机排列每个微步重新抽取，每张图独立，独立随机数生成器不扰动数据/噪声/CFG dropout 的随机流。平均目标不是 CLS token。随机排列允许少量位置偶然保持，不是严格错排。

共4500个新增 optimizer steps，5个终点。旧 baseline 只用于输出头对照。生成比较重新训练 baseline，保证本次所有终点预算、初始化、代码相同。层号从0起算，训练 blocks[8]。

## 测什么

- 5组终点各生成10000张，固定采样 seed42，raw model，Heun250，CFG1.5、CFG channels3、cycle labels。FID主指标，同时报告sFID、IS。不把10K FID当50K结果。
- 5个终点以及 baseline/full 的500步快照，测 t=.1/.5/.9、条件/无条件、layers8/11 的**重新拟合线性读出**（不是训练投影头的损失），含类均值与类内乱序对照。同一原图级 train/heldout 划分，每类16张拟合、4张测试。
- 同一测试原图与噪声测逐图速度MSE。t越大越接近干净图像。
- 训练日志记录flow和实际加权辅助损失。没有梯度修正规则。
- 中途快照不做FID，控制成本。中途只比较读出和速度误差；“停止仍保留终点收益”也不是已经识别出了教师的唯一因果机制。
- shuffle/mean同时改变目标可学习性和优化难度，因此固定系数不代表固定有效梯度强度。内容消融不是纯净的信息删除，不预先假设它们更好或更差。

## 上传与运行

将 `places365-teacher-mechanism-serial-upload-2026-10-11.tar.gz` 上传到项目根目录。压缩包只增加本次脚本、说明与测试，不覆盖旧脚本。不需要手工哈希校验。

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-teacher-mechanism-serial-upload-2026-10-11.tar.gz
sbatch scripts/places365_official_sit/slurm_teacher_mechanism_serial.sh
```

单卡单任务自动串行：输入检查 → 输出头对照 → baseline/full/stop/mean/shuffle训练 → 7组读出 → 5组10K评估 → 打包。不要同时启动两份。

可先提交缩小的真实数据/模型检查（单独目录，每组2步、不做FID）：

```bash
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_teacher_mechanism_serial.sh
```

CPU预检查不训练：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/teacher_mechanism_serial.py --stage precheck
```

24小时是单次Slurm申请时间，不是总耗时承诺。超时后再次提交同一脚本。训练从最近完整保存点恢复，已通过身份检查的结果跳过。中断的采样尝试不会从半张集合继续，将重新采样该组；旧尝试保留。没有服务器实测吞吐，不能保证一周内完成，先看前100步日志以及第一组采样速度估算。

## 依赖和空间

沿用现有 mcr2diff 离线环境（Python3.10.13、torch2.1.2、torchvision0.16.2、timm1.0.27、numpy1.26.3）。不运行pip。服务器不得联网。

依赖现有 paired cache、DINOv2源码/权重、ImageNet初始化、VAE/ADM，以及 core observation/core weights、intervention calibration 的现有协议和保留权重。沿用旧严格检查，因此 core 的baseline/repa/repa_linear及相关协议也需要保留。缺依赖先报错，不偷偷重建或下载。

预计应预留约100–120GiB新增空间（含完整AdamW状态、两份中途快照、5组终点和采样），不是精确配额承诺。共享文件系统free space不等于个人quota，请先确认个人额度。全部保留，不自动删除。小测试也保留状态。

## 下载

成功末尾打印：

`results/places365_teacher_mechanism_serial_v1_RESULTS.tar.gz`

只需下载这一个证据包，含训练日志/协议、逐图误差、读出结果、Jacobian矩阵和FID/sFID/IS。模型大文件留在服务器 `results/places365_teacher_mechanism_serial_v1/train/`。如果任务没完成，不应把缺失结果当成负结果。

本地验证命令：`python -m unittest tests.test_teacher_mechanism_serial -v`。全量实验需要服务器真实数据，单元测试通过不等于全量结果已验证。固定随机流不承诺跨GPU/PyTorch版本bitwise一致。
