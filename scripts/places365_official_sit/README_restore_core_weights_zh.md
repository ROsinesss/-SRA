# 恢复三个核心模型，只保留、不清理

本次只准备后续研究所需的baseline、MLP REPA、linear REPA三个模型。不运行新的跨层/空间/功能干预分析，不重复10K采样，不改论文。

## 上传与运行

上传 `places365-core-weights-upload-2026-10-09.tar.gz` 到服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-core-weights-upload-2026-10-09.tar.gz
sbatch scripts/places365_official_sit/slurm_restore_core_weights.sh
```

只提交这个新脚本一次，一张A100串行处理三组。**不要重新提交旧的六组自动清理脚本。**增量包不覆盖旧trainer，也不安装依赖；使用现有mcr2diff Python与本地数据/教师，服务器无需联网。用户不需要手动哈希校验。

可选路径/协议检查（不训练）：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/restore_core_weights.py --stage precheck
```

Slurm申请24小时，不是实测耗时承诺。没有5次10K采样，这次主要成本是三组重训、原留出诊断与probe。若超时，提交同一脚本恢复到最新100步保存点。此脚本不会调用清理流程。

## 如何判断复用还是重跑

只检查旧已知目录 `results/places365_mechanism_pilot_v1/train/{baseline,repa,repa_linear}`，不全盘搜索未知checkpoint。

只有旧final与旧评估记录字节摘要一致、latest为相同协议的1000步、两份主干张量相同、projector结构正确及小证据完整，才复制到新目录复用。只剩final而缺少匹配投影头的latest，也会选择重跑，避免给两个不匹配的组件配对。旧文件始终不改动。

缺失/损坏/不满足复用条件时，调用**原封不动的**`mechanism_pilot.py`：seed0、1000步、microbatch8×accum32、lr2e-5、blocks[2]，baseline无辅助，MLP/linear λ=.5。直接从统一预训练权重开始，不从弱约束或冲突处理组接续。

开始前逐项核对旧归档生成的reference与当前训练协议，包含源码、配对缓存、划分、初始化、教师权重/代码。任一改变会停止而不是悄悄生成另一套实验。原依赖文件必须仍在；增量包不携带大权重或原数据。新目录恢复失败时保留现场，不自动删除文件或清空标记。

## 保留在哪里

```text
results/places365_core_weights_v1/train/baseline/
results/places365_core_weights_v1/train/repa/
results/places365_core_weights_v1/train/repa_linear/
```

每组都有：

- `checkpoint_final.pt`：最终raw主干，后续分析用。
- `projector_final.pt`：配套投影头；baseline无投影参数，保存空objective及协议签名。
- `latest.pt`：完整最终训练恢复文件，包含主干、投影头、Adam状态、采样器和随机状态。
- 原训练日志、初中末诊断、probe及metadata。

本流程不删最终权重、不删latest、不清理旧文件。latest仍按原trainer方式每100步覆盖一个恢复点，不创建1000份历史checkpoint。建议额外预留至少20GiB服务器空间以覆盖三组文件和原子保存临时副本；不是精确容量或个人配额检查。

## 完成后下载什么

只下载小报告：

```text
results/places365_core_weights_v1_REPORT.tar.gz
```

模型大文件留在服务器，不塞入这个包。报告包含保留权重摘要、旧协议参考、诊断/probe对比以及训练日志。

若新final与旧评估权重字节相同，报告写明字节匹配。若不同，明确标记 `NOT_REEVALUATED_DO_NOT_ASSIGN_OLD_FID`。即使诊断相近也不把旧FID直接当作新权重测评结果；我们验收后再决定是否需要采样重验。文件序列化差异本身也可能导致摘要不一致，因此不一致不自动等于模型数学上不同。

## 测试与边界

本地测试：`python -m unittest tests.test_restore_core_weights tests.test_mechanism_pilot -v`。

覆盖旧文件复用/复制、head导出、协议及内容验证、破损latest转重跑、错误projector/主干拒绝、旧FID不误用；同时跑原训练器的小模型测试。独立subagent发现的两项问题已修复并复核。服务器完整重训/剩余配额/墙钟时间仍需实际运行确认。
