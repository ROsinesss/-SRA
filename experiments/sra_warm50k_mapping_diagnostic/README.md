# 50K映射门控失败：短诊断，不训练

对应job282293：393216个hidden元素中1个超出原atol/rtol，relative L2约4.9e-7。
目前只知道严格检查未通过，不能预先宣布模型错误或仅为数值误报。
legacy在GPU构造时间步频率，官方SRA在CPU构造再搬GPU，这是待隔离的具体计算差异。

本包不覆盖原实验、不改阈值、不更改训练、不生成样本、不启动1000步训练。
原始MISMATCH保留；即使部分前向失配，也收集后续所有层及公共梯度Adam检查。

## 上传和运行

上传 `sra-warm50k-mapping-diagnostic-upload-2026-10-26.tar.gz` 到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-warm50k-mapping-diagnostic-upload-2026-10-26.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_warm50k_mapping_diagnostic.sh
```

只提交这个诊断。原评估job282294已经DependencyNeverSatisfied，可以由用户执行`scancel 282294`取消；
不删除任何结果。不要重新提交原训练wrapper。
一个A100任务，1h是上限而非实测耗时；实际只读2GB来源、少量前向和一次临时Adam更新。

## 检查范围

Dataset: reuse the full Places365 training latent cache; no download or network needed.
必须保留原失败目录`results/places365_sra_warm50k_1k_v1`的PROTOCOL和FAILED_RETAINED SUMMARY，
以及原50K source/metadata和完整缓存。只用第一批两行、seed0、三个固定时间点0.1/0.5/0.9。
来源为 `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`；
缓存为 `data/places365_train_latents_official_hflip`。不需要重新上传或下载大模型。

1. 核对原失败源码、来源和metadata未改变；逐tensor核对转换后的权重。
2. 在原始路径上收集patch、时间编码、类别、条件向量、全部12层与速度输出，不首错即停。
3. 只在legacy模型实例的诊断上下文中匹配官方CPU频率计算，重复完全相同输入。
4. 原阈值保留：前向atol=rtol=1e-4且relativeL2≤2e-5，Adam/参数atol1e-6、rtol1e-5。
5. 用真实FM梯度在两种输出形状中回放同一梯度，核对参数、更新量、Adam矩及50001步计数。

收据中的DIAGNOSTIC_COMPLETE只表示检查完成，不代表原检查PASS，不会自动放行训练。
只有实际源/目标weight identity、时频隔离和Adam检查的组合结果才能决定后续修复。
即使控制组全部MATCH，也只定位当前两图三时间点，不宣称所有模型/输入均已复现。

## 下载和测试

结束下载：

```text
results/places365_sra_warm50k_mapping_diagnostic_evidence_时间.tar.gz
results/places365_sra_warm50k_mapping_diagnostic_evidence_LATEST.json
```

包内只有诊断JSON、原失败小收据和来源代码，不包含模型、特征大张量或NPZ。
本机CPU测试：`python -m unittest discover -s tests -p test_sra_warm50k_mapping_diagnostic.py -v`。
测试与可选本机GPU小模型检查不是服务器真实50K/A100证据。
环境沿用Python3.10.13/torch2.1.2/CUDA12.1，完全离线，不安装、不手工hash检验、不清理。

| 产物 | 命令 | 运行边界 |
|---|---|---|
| 真实50K原始/隔离/Adam诊断JSON | `sbatch scripts/places365_official_sit/slurm_sra_warm50k_mapping_diagnostic.sh` | 一张A100，1h上限，不训练或采样 |
| 本机小模型及收据测试 | `python -m unittest discover -s tests -p test_sra_warm50k_mapping_diagnostic.py -v` | CPU路径；有CUDA时额外测小向量，不能替代服务器检查 |

缺失或被修改的原始来源/失败收据会直接拒绝运行，此时查看Slurm的`.err`，可能不会产出新包。
