# 核心三模型：同类内容读出 + 当前权重生成评估

内部研究增量包，依赖上一轮已成功运行的服务器项目。无需联网、安装或重训，不修改论文。不删除任何已有权重，不执行旧脚本的 finish_arm/清理函数。

## 一条作业完成两项工作

把 `places365-core-content-upload-2026-10-10.tar.gz` 上传到项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-core-content-upload-2026-10-10.tar.gz
sbatch scripts/places365_official_sit/slurm_core_content_followup.sh
```

作业先分析三个模型，再顺序采样/评估，每次只使用一张 A100 40G。申请8 CPU、40G主存、24h。尚未实测完整运行时间，24h是申请时限，不是耗时保证。沿用服务器 mcr2diff Python3.10/torch2.1.2 环境，Slurm直接调用解释器。

准备至少约20GiB可用个人配额，建议留30GiB余量：3×10K PNG、NPZ和临时采样模型副本都会保留。此为容量估计，不是实测；共享文件系统 df 空闲不代表个人配额。失败的采样尝试也保留，因此重试会继续占用空间。不要同时提交多个本作业。

完成后只下载：

```text
results/places365_core_content_v1_RESULTS.tar.gz
```

不需要手工哈希验证。程序会自动检查此前的协议、模型和数据，防止评错模型或混入旧结果。

## 必需的已有文件

- `results/places365_core_weights_v1/train/{baseline,repa,repa_linear}/checkpoint_final.pt`、`projector_final.pt`、`metadata.json`。
- 上一轮服务器的 `results/places365_core_observation_v1/PROTOCOL.json`，不能删除。
- `data/places365_geometry_pilot_spc64`、`pretrained/dinov2`、DINOv2权重。
- 本地VAE目录、ADM真实数据参考NPZ和Inception graph，路径沿用此前评估配置。
- 此前的 mechanism、geometry、restore、observer和采样评估代码。增量包不替换这些文件，也不上传大模型。

## 测什么

| 阶段 | 固定设置 | 输出 |
|---|---|---|
| 同类内容读出 | 3模型 × t=0/0.1/0.5/0.9 × 条件/null × block 2/5/8/11（零基） | 24个JSON、96组逐层记录 |
| 当前模型生成评估 | 每模型10,000图，raw model、seed42、Heun250、CFG1.5、cfg_channels=3、cycle标签、batch8 | FID/sFID/IS及完整协议 |

二者均由上面的 sbatch 命令生成。仍是单训练seed，10K结果不能直接与论文50K比较。

读出使用每类16张生成训练原图拟合（5840张），每类4张未参加生成训练的原图测试（1460张）。仅选原图，不把翻转当独立样本；面板比前轮扩大，因此不直接比较两轮读出绝对数值。噪声继续按原图固定、跨模型复用。

先对教师token归一化，再仅用拟合集估计每类、每位置的教师均值和主干均值。主干/教师都减去各自的训练类均值，用固定ridge=1拟合残差映射；测试时仍减同一训练均值，不拟合测试样本。

三套对照：

1. 正确图片配对的残差读出。
2. 拟合集内教师目标换成同类另一张图（整图固定循环错配，位置不打乱），重新拟合同样读出；只是一种负对照，不是置换显著性检验。
3. 仅输出训练教师的类别/位置均值，不读取学生特征。

报告：逐图教师MSE/残差余弦；同类4张留出图的匹配率（并列按比例给分，类均值基线25%）；同类图像对预测差异与真实教师差异的误差和余弦。图像对差异消除任何对同类图片都相同的预测，帮助防止类均值估计误差误导结论。

这仍是监督诊断：null分支的读出阶段也用真实类别做中心化。不能称为模型本身完成分类或获得新互信息。图像差异可能包含颜色、纹理、布局等，不能仅凭改善认定学到了“空间语义”。线性读出失败不等于信息不存在；改善不等于后续网络实际使用。

## 中断与恢复

重新提交同一脚本即可。读出按完整cell恢复；生成评估按完成模型恢复。**未完成模型的采样从头开始**，不拼接中断样本，以保持随机数协议。原尝试保留，不自动删除。

高级排查入口（无需日常使用）：

```bash
python scripts/places365_official_sit/core_content_followup.py --stage precheck
python scripts/places365_official_sit/core_content_followup.py --stage readout
python scripts/places365_official_sit/core_content_followup.py --stage eval
```

两阶段都完整且检查通过后才生成最终包。包内含协议、逐图/逐类指标及生成指标，不包含巨大权重或样本。采样器在NPZ转换时处理自己的临时npy，不清理训练权重、最终PNG/NPZ或旧实验目录。

## 开发检查

`python -m unittest tests.test_core_content_followup.ContentTests -v`：本地8项测试通过，包括真实小型模型CPU/CUDA路径、只使用训练均值、同类错配、匹配基线、模型权重不变。没有本地运行完整10K采样或服务器A100集成；不保证GPU逐位一致。实验结束后再验收结果和讨论功能干预。
