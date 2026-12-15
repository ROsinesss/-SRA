# SRA 辅助损失强度：只读 checkpoint 诊断

日期：2026-10-30。只比较现有权重上的梯度和内存影子单步，不续训、不采样、不跑FID、不更新EMA、不保存新权重、不清理旧文件。

## 问题与范围

| 状态 | 权重进度 | 原训练配置 |
|---|---:|---|
| common50k |50K|共同成熟Places365 raw baseline、映射后的主干Adam、相同fresh head、同步教师 |
| cosine05 |51K|原cosine最大λ0.5、headLR2e-5、教师EMA0.99 |
| lambda02 |51K|A：最大λ0.2、headLR2e-5、教师EMA0.99 |
| headlr1e4 |51K|B：最大λ0.5、headLR1e-4、教师EMA0.99 |

每个冻结状态内部比较 **λ=0、0.2、0.5**。不同已训练状态的比较不是单纯改变λ的实验。common50k采用反事实固定系数，不声称重放原训练第1步的λ=0预热。

使用完整`latest.pt`中的raw学生、训练教师、主干及投影头Adam历史。推理EMA不提供教师目标，也不拿EMA权重配raw Adam进行诊断。

| 输出 | 内容 | 结果命令 |
|---|---|---|
| `cells/*.json` |分组FM/aux梯度、强度和方向、λ0/.2/.5影子Adam单步、独立probe变化、恢复检查 |下方`sbatch` |
| `summary.csv` |所有cell的长表数值，便于后续比较 |同一次作业 |
| `SUMMARY.json` |完成32个cell与内容回执 |同一次作业 |
| evidence tar.gz＋LATEST |小型返回证据，无权重或图像 |同一次作业 |

梯度按完整global batch256累积，再计算范数和方向，不能把微批cosine或范数平均。主干共享早层、后续层和投影头分开，head没有FM梯度时比值无定义，不能用0/epsilon伪造。后续block对早层aux没有直接梯度是结构预期，不代表完全没有间接训练影响。

每个状态使用四种学生噪声σ范围：uniform[0,1)、low[0,.25)、mid[.25,.75)、high[.75,1)。每种2个固定批次，合计 **4状态×4噪声范围×2批次=32 cell**。教师仍为`clamp(sigma-.2U,0,1)`、共享同一clean latent/Gaussian noise及实际类别drop。固定mask遵循原0.1类drop分布。官方cosine维度、学生h2及教师h7保持。

所有状态共用相同数据/噪声/时间/mask，使用局部生成器seed43127，不改变历史训练RNG。一次影子更新后使用独立probe测FM，随后恢复原模型、Adam、梯度、RNG及模式；不更新教师。

## Data / 服务器已有离线文件

The dataset is the existing prepared Places365 training latent cache at data/places365_train_latents_official_hflip; no downloads are performed.

Dataset是已准备的Places365完整训练latent cache `data/places365_train_latents_official_hflip`。不下载任何数据或模型，不需要VAE/ADM/Inception运行。保持这些现有文件：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及`run_metadata.json`。
- `results/places365_sra_cosine_teacher_1k_v1/cos_ema099/train/sra/latest.pt`及metadata/TRAIN_DONE、原PROTOCOL/SUMMARY/MAPPING_GATE。
- `results/places365_sra_cosine_ablation_1k_v1/lambda02/train/sra/latest.pt`和`headlr1e4/train/sra/latest.pt`及对应JSON回执、原PROTOCOL/SUMMARY/MAPPING_GATE。
- 已上传的旧代码依赖，包不会覆盖它们。

缓存按相邻“原图、hflip”排列。每个cell先抽512个不同原图ID，一半用于update、一半用于probe，每个原图随机选一个variant，所以两端没有同原图泄漏。**但probe仍来自模型训练过的full训练cache，不是未见过的validation set**。本诊断只提供局部优化影响，不声称泛化风险或FID因果解释。

## 上传与提交，一张A10040G

上传 `sra-aux-strength-upload-2026-10-30.tar.gz` 到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-aux-strength-upload-2026-10-30.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_aux_strength.sh
```

只有一个串行Slurm作业，4个状态依次加载，32个cell逐个完成。无需新权重、pip安装或手工SHA检查；程序自动验证输入身份和不变性。12h只是调度上限，不是耗时承诺，实际耗时需A100首批记录确认。

如果中断，确认原作业结束后重新提交同一条`sbatch`。已完成cell必须通过协议、fixture、内容签名和恢复检查才跳过，未完成cell从源状态重新诊断，不续训模型。

| 操作 | 命令 |
|---|---|
| 完整诊断 / 中断恢复 | `sbatch scripts/places365_official_sit/slurm_sra_aux_strength.sh` |
| 只做输入预检 | `sbatch --export=ALL,PHASE=precheck scripts/places365_official_sit/slurm_sra_aux_strength.sh` |
| 只重新收集小证据 | `sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_aux_strength.sh` |
| 本地CPU测试 | `python -m unittest discover -s tests -p 'test_sra_aux_strength_*.py' -v` |

完成后只下载：

```text
results/places365_sra_aux_strength_evidence_时间戳.tar.gz
results/places365_sra_aux_strength_evidence_LATEST.json
```

LATEST须为`COMPLETE`，不是`PRECHECK_COMPLETE`或`INCOMPLETE`。返回小JSON/CSV、输入回执及代码，不含大权重、优化器负载或样本。原权重和cache全部保留。

## Environment / 限制

沿用服务器离线Python3.10.13、torch2.1.2、Linux glibc2.17和一张A10040G；requirements.txt仅记录既有版本，不要求重新安装。生产FP32、TF32关闭、deterministic math-SDPA，避免更换混精造成不同诊断。Windows本地用CPU tiny真实模型测试，不能代替实际A100完整执行。

本次没有预设测量结果。非零aux主干梯度说明局部作用存在，不证明教师知识有用；负cosine不自动等于有害；影子一步probe变化不等于最终生成质量变化。只有最终权重，不能声称重建了最初200步的冲击。小幅FID是否稳定仍需要独立的不确定性证据，本代码不新增训练或FID。
