# SRA 一次更新隔离检查

本轮是数值排查的收尾，不再做一轮1000步训练，不计算FID，也不把之前v2的MISMATCH改写成通过。

## 问什么、怎么测

| 环节 | 独立检查 |
|---|---|
| 实际差异 | 在v2兼容路径下真实更新一次，然后重放固定输入，保留更新后各层余差 |
| Adam | 从相同公共参数出发，给两侧相同的实际参考梯度（已经裁剪），运行真实AdamW两次；第二次含非零历史moments，比较参数、增量和状态 |
| 状态传播 | 先只同步学生主干及投影头，再同步教师；复制全部公共state，包括pos_embed；验证逐位相等后重放全部层 |
| EMA | 同一教师起点、同一已更新学生，比较真实官方mul/add与本项目lerp/buffer-copy；另测完全匹配EMA算术与位置编码处理的反事实路径 |
| 损失归约 | 对完全相同预测/目标，比较官方平方→逐样本mean→batch mean与F.mse_loss的数值、输出梯度 |
| 4/8通道线性层 | 同hidden、映射后公共权重、同输出cotangent，比较16/32个patch输出的前向/反向，未使用通道梯度必须为0 |

Adam隔离逐参数执行，因为foreach=False、weight_decay=0且状态不跨参数耦合。两次都使用参考第一次更新的同一实际梯度，不冒充原训练第二步梯度。两套lr/clip配方各测一次，裁剪不在两侧独立重算，以免把上游差异混入Adam。

FM和线性层同时有FP32及FP64比较；FP64公式检查用atol1e-12/rtol1e-9，FP32维持原atol2e-6/rtol2e-4，参数增量保持atol2e-6/rtol2e-3。每项同时报告bit_identical，不混淆容差通过和逐位一致。

保留EMA严格可观测增量专项及no-op/错误decay负对照，新增实际Adam no-op/错误lr、线性输出cotangent反号负对照。不会用没有教师变化的空测试证明EMA正确。

## Data 和环境

Data: no external dataset, images, VAE, DINO, network or evaluation reference files are needed. Fixed synthetic latent inputs only; full checks use existing `pretrained/disploss_checkpoints/sit_b2_disploss.pt` as a numerical fixture.

沿用服务器mcr2diff环境：Python3.10，torch2.1.2、torchvision0.16.2、timm1.0.27、numpy1.26.3。requirements只记录版本，**不安装、不联网**。固定seed0、FP32、关闭TF32、math SDPA、deterministic及CUBLAS_WORKSPACE_CONFIG=:4096:8。

服务器仅用一张A10040G串行执行tiny/full与两套优化配方。每case只做1次真实优化更新，其余为重放和独立算术检查；不保存大型张量/新checkpoint，不改旧训练源码、论文或结果。作业上限1小时是资源限制，不是实测ETA。只有数值测试，具体耗时待A100实测。

## 上传与运行

把`sra-update-isolation-upload-2026-10-18.tar.gz`上传到项目根目录，执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-update-isolation-upload-2026-10-18.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_update_isolation.sh
```

无需手动SHA。包中含固定官方与v1/v2工具的相同字节副本，以及新增隔离代码；已有23项项目依赖自动检查，不覆盖共享训练实现。

| 要得到的结果 | 命令 |
|---|---|
| 本地CPU smoke | `python experiments/sra_update_isolation/run.py --suite tiny --device cpu --output-root tmp/sra_update_isolation_smoke` |
| 单元/真实小模型测试 | `python -m unittest discover -s tests -p test_sra_update_isolation.py -v` |
| A100完整隔离 | `python experiments/sra_update_isolation/run.py --suite all --device cuda` |

只下载最后打印的`results/sra_update_isolation_时间戳_ID.tar.gz`。即使Slurm失败也下载，包内REPORT.json/REPORT.md包含失败gate或执行错误。不会复用旧完成缓存。

## 停止条件

- `ISOLATION_GATES_PASS`：共同输入的Adam比较通过且逐位一致、同步全部状态后激活逐位一致、EMA匹配算术后逐位一致、FP64公式和错误对照通过。原生FP32各细小差异仍单独报告，不把v2历史判定覆盖。
- `ISOLATION_REQUIRES_ATTENTION`：有隔离gate失败，查看具体位置，不能自动归为浮点误差。
- `ERROR_NOT_VERIFIED`：缺依赖/资产、执行错误或case不齐，不能当通过。

即使gates通过，也只说明该有限夹具下差异可被隔离；要结合FM/linear/EMA各项和原生重放判断，不自动声称每个历史误差来源已定量解释。它不是SRA论文训练收益复现，也不是完整TF32/AMP/RNG/VAE/采样流程核对。完成这次检查后，不继续追求两个独立实现自主更新后每个隐藏元素长期同步。
