# SRA 数值定位与兼容修复 v2

本轮只定位数值差异并继续核对，不训练1000步，不采样/FID，不保存大checkpoint。旧报告的`MISMATCH`保留，旧训练实现、共享`models/dit.py`与官方vendor源码不修改。

## 检测与修复范围

1. 真实模型先做四种**不更新权重**的前向对照：原路径、只对齐时间编码的CPU频率计算、只对齐教师noise-time计算顺序、两项同时对齐。
2. 实际捕获patch embedding、时间/类别嵌入、首block输入和条件向量、全部12层隐藏状态、投影输出、速度输出，定位第一个非零差和第一个超阈值位置。
3. 失败项增加元素总数/超阈值数量、RMS、最坏元素值与容差之比。阈值不放宽，不使用整体误差替代逐元素判定。
4. 候选侧兼容路径只把两项浮点求值方式对齐官方；参照侧不变。时间编码复用固定官方频率函数；教师输入直接在官方noise-time中计算，避免sigma→r→sigma反复抵消。每项作用由上面的2×2对照单独记录，不能预先声称GPU根因已经确定。
5. 在此兼容路径下，两套配方、两个模型尺寸都执行2步loss/gradient/Adam/EMA核对。真实模型的2个microbatch分别覆盖sigma=[0.015625,0.25]与[0.625,0.9375]。遇到数值MISMATCH不再跳过后一配方；环境/执行错误单独标为未验证。

这些兼容处理只安装在本次核对的候选模型实例及工具函数上，不偷偷改旧实验。它们是否能消除A100差异，需要服务器结果确认。即使兼容路径全部通过，也**不等于原路径通过，不等于此前负结果原因已查明，更不等于复现SRA论文收益**。

## 数据与环境

Data: no external dataset, network, VAE, DINO, or images are needed. Full-size checks use the existing `pretrained/disploss_checkpoints/sit_b2_disploss.pt` as a common numerical fixture. No checkpoint is written or overwritten.

沿用mcr2diff环境，Python3.10、torch2.1.2、torchvision0.16.2、timm1.0.27、numpy1.26.3。依赖已存在时不安装、不联网；requirements仅作版本记录。固定seed0，FP32，关闭TF32，仅math SDPA，deterministic algorithms，CUBLAS_WORKSPACE_CONFIG=:4096:8。模型/helper依赖自动检查，不需要手动SHA。

## 上传与提交

上传`paper-workspace/submission/sra-numeric-parity-v2-upload-2026-10-17.tar.gz`到服务器项目根目录，然后执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-numeric-parity-v2-upload-2026-10-17.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_numeric_parity_v2.sh
```

一个A10040G作业内串行完成，不新增大权重。v1服务器用时约73秒；v2增加了逐层诊断与未跑配方，不能据此给出实测ETA，仍是小型数值测试，Slurm上限1小时。

## 本地测试与结果命令

| 目的 | 命令 |
|---|---|
| 单元/真实小路径测试 | `python -m unittest discover -s tests -p test_sra_numeric_parity_v2.py -v` |
| CPU端到端smoke | `python experiments/sra_numeric_parity_v2/run.py --suite tiny --device cpu --output-root tmp/sra_parity_v2_smoke` |
| CPU真实模型仅前向定位 | `python experiments/sra_numeric_parity_v2/run.py --suite all --device cpu --forward-only --output-root tmp/sra_parity_v2_full_forward` |
| 完整服务器核对 | `python experiments/sra_numeric_parity_v2/run.py --suite all --device cuda` |

下载最后打印的`results/sra_numeric_parity_v2_时间戳_ID.tar.gz`。即使Slurm显示FAILED也下载；包内JSON区分`diagnostics`（原路径和各兼容对照）与`cases`（兼容后2步更新测试）。保留旧包，不清理。

- `COMPATIBLE_PATH_MATCH_ORIGINAL_REPORTED_SEPARATELY`：全部兼容case通过；仍需阅读原路径诊断。
- `MISMATCH`：兼容后仍有项未通过，不自动放宽阈值。
- `ERROR_NOT_VERIFIED`：缺依赖/资产/执行错误或case未完成，不能算通过。
- `FORWARD_DIAGNOSTICS_ONLY_NOT_UPDATE_VERIFIED`：用户显式选了`--forward-only`，只定位前向，不是更新核对通过。

FP64专项只用于EMA公式灵敏度；没有将整个768维网络强制转FP64来抹平原FP32路径差异。完整训练、TF32原训练路径、VAE、RNG全轨迹、采样与FID不在本轮范围。
