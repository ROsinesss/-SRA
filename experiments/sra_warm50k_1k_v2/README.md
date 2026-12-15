# 50K→51K三组续训 v2：仅修复转换检查的时间频率路径

本轮保留全部v1与诊断源码、权重和失败记录，只上传新增v2文件。
修复范围：转换门控中的旧模型参考分支临时采用官方CPU时间编码频率。
前向atol=rtol=1e-4、relativeL2≤2e-5，以及Adam的原阈值全部不变。
生产学生/教师、损失、优化器、数据与评估路径没有改变。

## 上传后只提交一次

把 `sra-warm50k-1k-v2-upload-2026-10-26.tar.gz` 上传到服务器项目根目录，然后执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-warm50k-1k-v2-upload-2026-10-26.tar.gz
bash scripts/places365_official_sit/submit_sra_warm50k_1k_v2.sh
```

自动提交train与afterok eval两个任务，每次只用一张A10040G。
训练任务先重做严格映射/Adam检查、三组GPU smoke与VAE预检，再串行训练三组。
训练成功后评估任务才开始，六套采样与指标串行运行。
两个任务各申请24h上限，不代表实测耗时，不需要同时占两张卡。
若eval提交失败，按照输出的recovery命令补交eval，不要重复提交两组任务。

默认目录 `results/places365_sra_warm50k_1k_v2`，禁止使用v1、诊断或源模型目录。
如需另一次重跑，仅使用v2名称后带安全`_suffix`的新RUN_KEY；相同目录只允许同协议断点恢复。
原job282294若仍在DependencyNeverSatisfied，取消它即可；不要删除原失败目录。

## 保持不变的实验

| 项目 | 配置 |
|---|---|
| 共同起点 | Places365 baseline raw及Adam，50000步 |
| 三组 | baseline、原始SRA目标、h10−h2岭残差Top64软ZCA目标 |
| 续训 | 每组新增1000步，终点51000，单训练seed0 |
| 优化 | 源lr2e-5，micro8×32=global256，clip1，FP32/math-SDPA |
| 辅助项 | 学生h2、官方head、Smooth-L1 beta0.05；EMA0.99，局部200步λ从0升到0.2后恒定 |
| 评估 | 每组raw/EMA各10K，seed42、Heun250、CFG1.5、同VAE/ADM，FID/sFID/IS |

不加余弦衰减、门控、patch权重或新投影头。
两种辅助目标的比较包含目标层位差异，不能单独识别白化效果。
快EMA、预热与短程热启动是适配，不声称完成原论文完整预算复现。

## 数据与证据

Dataset: 离线复用完整Places365训练缓存，不下载、不安装、不升级环境。
必须保留：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及run_metadata.json。
- `data/places365_train_latents_official_hflip`，完整3606920行，不替换为spc64子集。
- `results/places365_sra_warm50k_1k_v1`内PROTOCOL.json和FAILED_RETAINED SUMMARY.json。
- `results/places365_sra_warm50k_mapping_diagnostic_v1`内PROTOCOL.json和SUMMARY.json。
- 原来已准备的VAE、ADM参考与Inception graph，均沿用原预检。

每次构建协议都校验原失败/诊断的签名、来源和具体通过项。
成功诊断只记录原因，不能代替新版MAPPING_GATE.json或GPU smoke。
所有旧来源内部自动核验，不需要用户手工执行hash命令。
新证据收据包含原失败和诊断的稳定摘要，以及新版门控/三组smoke/训练/评估记录。

## 下载哪些文件

仅在日志显示 `[status] COMPLETE` 后，下载末尾两行 `[download]` 指定的文件：

```text
results/places365_sra_warm50k_1k_v2_evidence_时间戳.tar.gz
results/places365_sra_warm50k_1k_v2_evidence_LATEST.json
```

TRAINING_COMPLETE只表示训练结束，六项评估还未完成，不要当最终结果。
大权重、滚动latest、Top64统计与生成样本全部保留在服务器，证据包只收小文件与统计。
建议预留约35GiB额外空间；脚本不会删除文件或备份，也没有检查个人quota。

## 测试与环境

沿用服务器Python3.10.13、torch2.1.2、CUDA12.1、A10040G；requirements记录既有环境，不是安装指令。
固定Python/NumPy/Torch随机源，TF32关闭、确定性math-SDPA。
局部CPU/可选小CUDA测试不替代服务器真实50K门控或FID评估。

| 结果/检查 | 命令 |
|---|---|
| 新版小模型与流程测试 | `python -m unittest discover -s tests -p 'test_sra_warm50k_v2*.py' -v` |
| 原实验回归测试 | `python -m unittest discover -s tests -p 'test_sra_warm50k_1k*.py' -v` |
| 全部训练及六项评估 | `bash scripts/places365_official_sit/submit_sra_warm50k_1k_v2.sh` |
| 中断后补交eval | `sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_warm50k_1k_v2.sh` |

补交eval前应确认训练任务已成功完成；若它仍在运行，使用提交输出中的afterok recovery命令。
