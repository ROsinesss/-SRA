# Short-budget SRA adaptation: fast EMA and alignment warmup

内部研究增量。单 seed0、每组1000次优化器更新，使用同一 ImageNet 预训练起点，
不是随机初始化，也不是原论文 ImageNet400K 完整复现。本版不覆盖官方 SRA 对照、
旧结果或投稿正文。没有新增下载、安装、白化、残差、门控、零滞后教师或层选择。

## 本次只改什么

初始化核查发现旧版已经在加载预训练、初始化 Places365 类别表、映射输出通道后
才 deepcopy 教师，没有漏同步。本版额外逐张量检查全部 state（含类别表、投影头、
固定位置编码）一致，并将检查收据保存。新类别表仍随机初始化，检查不等于它已训练好。

| 设置 | 新 baseline | 新 SRA 适配版 |
|---|---|---|
| 主干初始权重和类别表 | 相同，与旧版相同 | 同左 |
| 教师/评估 EMA | 固定0.99，初始完整复制学生 | 同左 |
| 主要反向目标 | 纯 FM | FM + lambda(k) × Smooth-L1 |
| 辅助权重 | 恒0 | update1=0，update200=0.2，之后0.2 |
| student / teacher | 第3块 h2 / 第8块 h7 | 同左 |
| 噪声 | sigma_T=clamp(sigma_S−0.2U,0,1)，同图同高斯噪声 | 同左 |
| 优化器 / 批量 | AdamW lr1e-4，clip1，global256=micro8×32 | 同左 |

`k` 为从1开始的**全局优化器更新**：
`lambda(k)=0.2*min((k-1)/199,1)`。不是每个 microbatch 升温一次。
EMA 在 opt.step 后只更新一次，不随梯度累积32次更新。没有额外的慢评估 EMA。
baseline 为保持随机数序列也计算教师诊断，但不反传辅助项，head grad=None；
第1步 SRA 同样反向只用 FM，不创建投影头 Adam 状态。
两组重新从同一预训练起点跑，不接着旧1000步续训。

0.9999 的半衰期约6931步，1000步后保留初始状态系数约90.48%；0.99半衰期约69步，
1000步后初始系数约0.00432%。这只是参数平均系数，不是 FID 或教师特征质量保证。
旧 EMA FID89 尚不能证明它导致 raw SRA 退化。本轮同时改动动量与升温，
有收益也不能单独归因于某一项。没有承诺 EMA FID 到20或 SRA 必然获益。

## 运行：上传压缩包、解压、提交一个 Slurm 任务

将 `sra-fast-ema-pilot-upload-2026-10-19.tar.gz` 上传到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-fast-ema-pilot-upload-2026-10-19.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_fast_ema_pilot.sh
```

不需要手动 sha256。脚本自动检查已有代码和资产身份，若不匹配则停止，不可绕过。
使用既有 mcr2diff 环境的绝对 Python，无 `source activate`。离线运行，不联网。
一个 A100 作业串行执行：预检 → 初始化同步核查 → GPU smoke → baseline1K → SRA1K
→ 两组各 raw/EMA 的10K采样/ADM评估 → 小证据包。

| Output / result | Command（项目根目录） | 说明 |
|---|---|---|
| 完整 FID/sFID/IS | `sbatch scripts/places365_official_sit/slurm_sra_fast_ema_pilot.sh` | 待服务器运行 |
| 只做 GPU smoke | `STAGE=smoke sbatch --export=ALL scripts/places365_official_sit/slurm_sra_fast_ema_pilot.sh` | 实际 micro8；测试升温两端，不是200步训练 |
| CPU synthetic真实模型测试 | `python -m unittest discover -s tests -p test_sra_fast_ema_pilot.py -v` | 本地审查，不代表 A100/FID 通过 |
| 已完成结果收集 | `python experiments/sra_fast_ema_pilot/run.py --stage collect` | 在服务器既有环境，读取本轮收据 |

申请24小时。上一轮训练约1小时/组，4套10K采样是主要耗时，整体约16–20小时只作
同机参考，不保证排队或运行时长。预留约30–40GiB新增空间；脚本不检查个人配额，
共享磁盘剩余空间不代表个人配额。所有原实验保留。

## Data / 已有本地输入

Dataset 为 Places365。数据获取已在先前配对 cache 准备阶段完成，本版不下载数据。
精确沿用旧版 `experiments/sra_official_pilot/` 的数据、划分、初始化与评估代码：

- `pretrained/disploss_checkpoints/sit_b2_disploss.pt`，旧 loader 优先 EMA 的 ImageNet 权重。
- `data/places365_geometry_pilot_spc64/`，23360原图×原图/flip，共46720行固定 VAE latent。
  split seed1729，训练40880行、留出5840行，同一原图不跨 split。scale 已包含，不重复缩放。
- `pretrained/sd-vae-ft-ema/`，本地 VAE。
- `data/adm/places365_val256_adm_reference.npz` 和 `data/adm/classify_image_graph_def.pb`。
- 旧版官方源码、依赖及采样包装器必须已在服务器；本包只新增文件，不覆盖这些依赖。
  全部依赖身份列在生成的 `PROJECT_SOURCES.json`。不是独立公开复现包。

## Evaluation / 解释结果

主要比较预先固定 raw SRA 对 raw baseline，EMA 对 EMA 为补充，不事后择优。
两组各评 raw/EMA：每套10000样本，seed42，Heun250，CFG1.5、前三通道 CFG，
cycle标签，同一 ADM reference/graph。训练 FP32、TF32关闭、math SDPA；采样沿用
原 BF16 autocast，VAE batch1/FP16。原版 loss、时钟包装器、投影头和梯度路径不变。
固定 Python/NumPy/torch/CUDA/sampler seed，启用确定性算法，不保证跨硬件逐位一致。

最终 SUMMARY 同时给出 FID、sFID、IS 与 SRA−baseline 差值。
FID/sFID负值更好，IS正值更好。先看同轮对照，再看旧版作背景。
baseline raw 的更新规则未改，测试验证其和旧版逐步一致，但跨环境结果仍需检查。
EMA raw 接近只能说明跟踪情况，不能代替教师 h7 内容有用性的证据。
辅助 loss 下降不能当作生成收益，单 seed10K结果也不等于统计显著。

## 保存、续跑、下载

默认结果路径 `results/places365_sra_fast_ema_1k_v1/`，与旧版完全分开。
两组各保留 `train/{baseline,sra}/checkpoint_final.pt`（raw与EMA）及
`latest.pt`（含 Adam、已完成步数、RNG、sampler）。每100步滚动保存，不堆积中间大权重。
warmup 由已保存的全局 step 恢复，不会重启升温。失败后同一 sbatch 命令重新提交。
已完成且身份一致的训练/评估跳过；改源码、设置或输入后不能复用旧完成收据。
中断采样重建独立 attempt，不拼接半成品。保留旧 attempt，不自动删除权重/样本。

结束只下载日志标出的两个小文件，不下载大模型：

```text
results/places365_sra_fast_ema_pilot_evidence_时间.tar.gz
results/places365_sra_fast_ema_pilot_evidence_LATEST.json
```

证据包含 protocol、全部源码、初始化同步收据、日志、EMA 跟踪诊断和四套指标，
不含大 checkpoint/NPZ。收到后再验收服务器数值，不提前宣布修复生成质量。
