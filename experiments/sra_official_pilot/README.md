# Official SRA — matched Places365 1K pilot

这是已完成数值隔离检查后的**训练收益对照**，不是继续逐数值排查。
单seed 0，两组各1000次优化器更新，使用同一ImageNet预训练起点，
并非随机初始化从零训练，也不是原论文ImageNet 400K完整复现。
本目录是内部研究增量，不是匿名投稿包，不改已投稿论文和旧实验代码。

## 直接运行（服务器离线）

上传 `sra-official-pilot-upload-2026-10-18.tar.gz` 到服务器项目根目录。
在已有 `mcr2diff` 环境运行，不安装依赖，不联网下载：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-official-pilot-upload-2026-10-18.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_official_pilot.sh
```

只提交这一个任务，串行完成所有阶段；无需手动校验哈希。
内部源码/资产身份检查自动进行，发现旧工程依赖不一致会停机，不能忽略。
Slurm使用环境的绝对Python路径，不用 `source activate`。
如果队列不接受24小时请求，请在提交前把 `#SBATCH --time` 调整为集群允许值。

| Result / output | Command (from project root) | 当前状态 |
|---|---|---|
| 全流程及最终FID/sFID/IS | `sbatch scripts/places365_official_sit/slurm_sra_official_pilot.sh` | 待服务器执行 |
| 仅预检+GPU smoke | `STAGE=smoke sbatch --export=ALL scripts/places365_official_sit/slurm_sra_official_pilot.sh` | 待服务器执行 |
| CPU synthetic真实模型测试 | `python -m unittest discover -s tests -p test_sra_official_pilot.py -v` | 以随附审查报告为准 |
| 最终指标与SRA-minus-baseline差值 | `python experiments/sra_official_pilot/run.py --stage collect` | 读取本轮完成收据，不生成新指标 |

完整作业申请24小时，不代表实测耗时。训练共2000个global-batch更新，
之后4次10K图像、250步Heun采样/ADM评估。以首100训练步日志和首轮采样速度估时。
预留约30–40GiB新增空间用于权重、临时打包数组、PNG/NPZ；个人配额需自行确认，
共享文件系统free不代表个人可用配额。本脚本不自动删除任何权重或采样。

## 两组究竟比较什么

| 项目 | 同轮baseline | 官方SRA |
|---|---|---|
| 初始模型 | 同一预训练backbone及相同官方head初始化 | 同左 |
| 优化器 | AdamW lr=1e-4, clip=1, wd=0 | 同左 |
| 预算 | 1000 updates, batch256=micro8×32 | 同左 |
| 主目标 | FM速度MSE | FM速度MSE |
| 辅助目标 | 不参与反传，head grad为None | 0.2×Smooth-L1(beta=0.05) |
| 对齐 | 只计算同一诊断以保持随机抽样顺序 | h2学生投影 → h7低噪声EMA教师 |
| 教师 | 原版EMA0.9999，初始复制预训练学生 | 同左 |

使用官方仓库 `https://github.com/vvvvvjdy/SRA` 的已固定源码
commit `1723f85069408f6df7d11db35549575c97bfa5b2`，
实际执行其 `sit.py`、`loss.py::SRALoss` 与从 `train.py` 提取的原始 `update_ema`。
不执行完整官方训练入口，不要求Accelerate或官方数据下载。
`ad=3/8` 是one-based block计数，对应项目zero-based h2/h7。

不加入白化、残差、快速EMA、warmup、timestep gating或梯度修正规则。
基线也计算未使用的教师/投影诊断，以保持相同随机抽样序列，但反向只用FM，
不是 `FM+0*aux`，head没有梯度和Adam状态。

两组FP32、禁用TF32、math SDPA，固定Python/NumPy/torch/CUDA及sampler seeds。
生产入口设置 `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，
启用deterministic algorithms；不保证跨torch/CUDA/硬件逐位一致。
原版loss在CPU抽sigma/teacher offset，在GPU抽noise/CFG dropout，原样保留。
梯度累积后统一clip一次，每个global update后更新一次EMA。

## 时间与初始权重接口

官方loss用sigma=0干净、1噪声；现有预训练模型用r=0噪声、1干净。
包装器传 `r=1-sigma` 并对速度输出取负，使**原始官方loss**与现有权重兼容。
存盘的官方SiT本身仍接收r并输出v_r，采样从r=0到1，不再取负。
8输出旧模型的final linear按 `[patch_position,channel]` 重排，选各patch前4通道，
并非简单取矩阵前半。新模型原生输出4通道，严格载入，不回转到旧8通道实现。
官方head保留其原版Xavier初始化（seed12345）；Places类别表固定seed0重置，
复制预训练无条件embedding。两组初始全state摘要必须一致。

## Data / 输入（全部是服务器已有文件）

Dataset: Places365. Reuse the existing local data cache listed below; no data
download is performed. This incremental package assumes the previously prepared
server project and is not a standalone dataset distribution.

- `pretrained/disploss_checkpoints/sit_b2_disploss.pt`：此前已审计的ImageNet预训练模型，原loader优先EMA。
- `data/places365_geometry_pilot_spc64/{DONE.json,rgb.npy,latents.npy,labels.npy,source_rows.npy}`：
  之前准备的Places365配对cache。23360原图，每张原图/水平翻转共46720行。
- 固定split seed1729，每类56原图训练、8原图留出，原图和flip不跨split；训练40880行。
- `pretrained/sd-vae-ft-ema/`：既有本地VAE（文件可在合法snapshot子目录）。
- `data/adm/places365_val256_adm_reference.npz`、`data/adm/classify_image_graph_def.pb`。
- 服务器既有工程依赖，字节身份列在 `PROJECT_SOURCES.json`；增量包不覆盖它们。

沿用cache中的一次采样固定VAE latent，scale0.18215，**不重新乘scale**。
这与官方训练中逐次采样VAE后验不同，和Places365子集/预训练迁移、FP32/累积
一起是本实验的明确范围，不能称原论文完整复现。不会再依赖DINO权重或已清理的旧实验ckpt。

## Evaluation / 如何判断有无收益

主比较预先固定为**raw对raw**，EMA对EMA作为补充，不按结果挑权重。
每组各评raw/EMA一次，共4个10K评估；seed42、Heun250、CFG1.5、前3通道CFG，
cycle类别标签、同一ADM reference/graph，采样batch8、VAE batch1 FP16。
模型采样沿用原sampler的BF16 autocast，配置与摘要均记录。
旧YAML的learn_sigma=true描述旧8输出，本实验由独立构造器明确覆盖为官方native4输出。

每个评估显式导出只含`model`键的所选state，防止旧sampler静默优先EMA。
结果在 `results/places365_sra_official_1k_v1/SUMMARY.json`，差值定义SRA减baseline。
FID/sFID负差值更好，IS正差值更好。只与**这轮新baseline**比较，不与旧25.365直接配对。
单seed/10K只回答该小预算下是否观察到改善，不构成统计显著或原论文收益复现。

## 保存、断点续跑与下载

- `train/{baseline,sra}/checkpoint_final.pt`：最终raw与EMA，保留。
- `train/{baseline,sra}/latest.pt`：滚动保存model/EMA/Adam/RNG/sampler，每100步覆盖一次，保留；
  不生成100份中间大checkpoint。
- `train/{baseline,sra}/records/`：训练日志和完成收据。
- `eval/{baseline,sra}/{model,ema}/`：四套独立采样和metrics。
- 全流程失败或超时后，**同一命令重新sbatch**，已完成且身份一致的阶段自动跳过；
  训练从最近的完整update恢复。采样中断后从新的attempt重采10K，不拼接半成品。
  原attempt仍保留，会额外占空间，不擅自清理。

结束后下载日志打印的两个小文件：

```text
results/places365_sra_official_pilot_evidence_时间.tar.gz
results/places365_sra_official_pilot_evidence_LATEST.json
```

证据包收集protocol、环境、训练曲线、初始化/完成收据、四组指标和源码，
不包含巨大权重或图片；这些留在服务器。收到证据后再审核结果，不提前承诺正收益。
