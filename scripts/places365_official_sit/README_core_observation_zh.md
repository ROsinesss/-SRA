# 核心三模型：表示、跨层与速度观测

这是现有实验目录的增量包，不是独立训练项目。只读取保留的 baseline、repa（MLP 投影）、repa_linear 权重，不训练、不删除权重、不重新采样 FID，不需要联网安装。

## 上传和运行

将 places365-core-observation-upload-2026-10-10.tar.gz 上传至服务器项目根目录，然后执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-core-observation-upload-2026-10-10.tar.gz
sbatch scripts/places365_official_sit/slurm_observe_core_models.sh
```

使用已有 mcr2diff 环境（Python 3.10、torch 2.1.2），Slurm 脚本直接调用环境解释器，不需要 source activate。不要重新安装依赖。需要上一阶段完整的代码、data/places365_geometry_pilot_spc64、pretrained/dinov2、pretrained/dinov2_vitb14_pretrain.pth，以及 results/places365_core_weights_v1 下三个模型的 checkpoint_final.pt、projector_final.pt、metadata.json 和各自 COMPLETE.json。latest.pt 保留但不读取。

单张 A100 40G，申请 8 CPU、40G 主存、24 小时。24 小时是申请上限，不是实测耗时；CPU ridge 拟合可能是主要耗时项。日志每完成一个 cell 报秒数，全部共 24 个 cell。超时后重新提交同一脚本，可跳过完整且校验通过的 cell。运行中不要修改代码、数据或权重，也不要同时提交两个观测任务。

完成后只需下载：

```text
results/places365_core_observation_v1_RESULTS.tar.gz
```

## 测量内容与命令

上述一条 sbatch 命令产生全部结果：

| 结果 | 文件 | 用途 |
|---|---|---|
| 输入与模型来源 | PROTOCOL.json | 面板原图行号、训练来源、权重与教师身份、环境、代码版本 |
| 教师自身对照 | teacher.json | 教师分类读出、几何、空间对应 |
| 三模型逐时刻/分支结果 | 每模型 8 个 JSON | 跨层表示及速度测量 |

每个模型观测零基编号 SiT block 2/5/8/11 的 block 输出。时间 t=0/0.1/0.5/0.9，0 是纯噪声，1 是干净 latent。分别测真实类别条件和 null 条件，两者不能混为一谈。

- 面板按原图划分：每类 4 张训练原图拟合读出（1460 张），2 张未参加生成训练的验证原图测量（730 张）。翻转变体不跨集合。不是用验证集选超参数。
- 表示：均值池化特征的线性分类、打乱训练标签对照；固定 16 个 token 的线性教师读出；仅用训练教师逐位置均值预测的 null 对照和去均值后的残差余弦；有效秩及类间/类内比值。
- 传播：四层同口径读出、教师 CKA、相邻观测层 CKA。所有拟合/标准化只使用训练面板。
- 空间：64 张固定验证图的水平翻转对应，分别使用对应翻转噪声和独立噪声。扣除训练集逐位置模板与图内 token 均值；同时报告 VAE 翻转非等变误差和退化 query 比例。
- 功能：同一批原图、同一噪声的逐图速度 MSE。不是完整采样轨迹，也不是 CFG 合成后的速度。
- 原投影头：block 2 的 16 token 余弦，只作辅助对照，不把投影头进步等同于主干进步。

固定噪声种子按原图索引生成，跨模型、时间、条件复用，不随 batch 划分变化。ridge=1 固定。代码记录每图指标，供后续成对分析。GPU 数值不承诺逐位一致。

## 解释边界

条件分支输入了类别标签，其类别可读性不能解释为从图像学到的语义；结合 null 条件与纯噪声对照解读。空间对应可能来自噪声、位置或 VAE 结构，不单独证明语义；退化向量的 argmax 存在并列，不能以匹配率作有效证据。教师均值 null 用于识别公共分量，并非完备的空间控制。

跨层可读性/CKA 是观察，不证明后续网络实际使用某信息。速度 MSE 变化也不证明 FID 改善。本轮仍是单训练 seed、小面板研究，几何统计样本量不同于旧审计，不能直接混用旧表数值。恢复权重与此前 FID 评估权重并非逐字节一致，旧 FID 不能当作这些权重的已验证结果。

结果包不含权重或大型特征缓存；服务器保留所有现有权重。内部自动校验用于防止错用数据和恢复状态，不需要手工 sha256 操作。

## 本地开发检查

```text
python -m unittest tests.test_observe_core_models -v
```

真实小型模型 CPU/CUDA 测试覆盖 hook、划分、噪声、空间对齐、读出、恢复校验与权重不变性；不等于服务器全尺寸实测。
