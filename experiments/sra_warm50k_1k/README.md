# Places365 50K→51K：baseline / SRA / Top-64残差软白化

三个匹配分支，各新增1000步、单seed。从已经在Places365训练过的同一50K **raw baseline** 出发，
不重新初始化365类embedding，不回到ImageNet权重，不复用旧52K或spc64子集的生成指标。
本轮尚未运行。这里的SRA保留原始教师目标及官方loss；EMA0.99、200步升权和50K热启动为本轮协议，
不是原论文400K预算的完整复现。Top64的保留方向不能预先解释成已经证实的“纯净语义/拓扑”。

## 一次上传、解压、提交

上传 `sra-warm50k-1k-upload-2026-10-26.tar.gz` 到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-warm50k-1k-upload-2026-10-26.tar.gz
bash scripts/places365_official_sit/submit_sra_warm50k_1k.sh
```

**只提交一次。** 自动创建两个afterok依赖的Slurm任务：先检查并训练三组，再串行评估六套raw/EMA权重。
每个任务只使用一张A10040G、24小时上限。第二个任务等待Dependency正常，不会同时占两张卡。
24小时是单作业上限，不是实测耗时；若评估中途超时，已完成的评估有独立DONE可核验后跳过。
不联网、不安装环境、不使用`conda activate`、不需手工SHA校验。

## 必需输入

Dataset: reuse the existing full Places365 training latent cache; no new dataset download.

```text
results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt
results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/run_metadata.json
data/places365_train_latents_official_hflip/latents.npy
data/places365_train_latents_official_hflip/labels.npy
data/places365_train_latents_official_hflip/metadata.json
```

严格指定源step50000和纯Places365 baseline身份，不自动退回另一个checkpoint。
使用原完整3606920个original/hflip缓存行，不换成spc64子集。ADM reference、Inception图和本地SD-VAE均沿用现有配置。
源权重、source metadata、缓存metadata/标签与数组header/stat会自动核验；不重复对巨大latents文件全量hash。

旧源是8输出通道的项目模型，新训练使用已数值核对的官方SRA原生4速度通道模型。
转换按**每个patch的前4/8通道**处理输出层，并对对应Adam矩做相同映射，不能直接取整个矩阵的前半。
全部365类embedding保持已训练值；新辅助头使用固定seed12345、三个分支完全相同。
教师从转换后的成熟raw学生整体复制，初始逐tensor同步，不使用旧慢速EMA作为新教师。
正式训练前自动做真实50K权重的前向及映射Adam一步检查，再做三个分支的两步GPU smoke和VAE decode。
smoke不会保存为生产权重；正式训练worker重新加载来源并重设匹配fork随机流。

## 三组的唯一方法差异

| 组 | 训练目标 | 学生层 | 教师目标 |
|---|---|---|---|
| baseline | 仅FM反传 | 无辅助梯度 | 仅计算匹配RNG的诊断，不参与训练 |
| SRA | FM＋SRA | h2 | EMA教师h7原始patch特征 |
| Top64 | FM＋残差软白化对齐 | h2 | EMA教师h10去空间均值，减去h2线性预测，再Top64软ZCA |

层号为zero-based：h2是第3块，h7是第8块，h10是第11块。
两辅助组均使用官方768→1536→768投影头、beta0.05的Smooth-L1及原768维mean。
第三组比较的是整套目标处理：教师层也由h7变成h10；不能把差异单独归因于白化或减浅层残差。
Top64仍在768维原通道坐标内输出，没有改成紧凑64维头或只在子空间计算损失。
同一干净latent、同一噪声与实际CFG标签配对；原SRA局部时间偏移`teacher_sigma=clamp(sigma-.2*U,0,1)`不变。
不改成teacher时间乘0.1，不新增低噪声门控或patch能量权重。

共享设置：full-cache，seed0，global256=micro8×32，AdamW lr2e-5、weight_decay0。
源骨干Adam状态恢复，新增辅助头组独立初始化；clip1、FP32、TF32-off、math-SDPA在三组一致。
clip1和确定性算术沿用当前已核对的SRA小实验底座，不声称旧50K训练本来就使用相同clip设置。

辅助教师/评估EMA均为0.99，baseline也记录同decay的EMA以便公平比较。
两辅助组权重相同，按**新增局部更新**计算：

```text
lambda(k) = 0.2 * min((k-1)/199, 1),  k=1..1000
k=1:0; k=200:0.2; k=1000:0.2
```

没有余弦衰减。lambda0时只对FM反传，head.grad保持None，不创建零梯度的Adam更新。
Top64统计EMA0.95、ridge0.01×浅层平均方差、epsilon0.05，每50个完成的新增更新刷新一次A/W。
统计首步从local0开始累积，第一步FM-only，第二步开始使用前一完成步的变换，不使用旧静态anchor。

## 分支、断点与保存

旧50K源没有完整RNG/sampler状态，因此三组统一使用fresh fork seed0与相同采样器。
这是**同一已训练权重/骨干优化器起点的匹配分支**，不是旧训练随机轨迹的逐位延续。
本轮新latest包含raw、EMA、Adam、sampler、全部RNG及Top64统计，重排队时可以精确恢复本轮分支。
日志同时记录local_step1..1000与global_step50001..51000。

新目录：`results/places365_sra_warm50k_1k_v1/`，子目录`baseline/`、`sra/`、`top64/`。
各组内部`train/sra`只是旧评估器的兼容槽位，不表示baseline也用了SRA损失。
保留源权重、每组final与一个滚动latest、Top64统计以及六份10K样本；不会清理服务器。
建议预留35GiB额外空间，包括原子写入临时空间；不是个人quota检测结果。

## 评估、恢复与结果命令

每个51000-step分支分别测raw和EMA，各10K样本、seed42、Heun250、CFG1.5前三通道、cycle标签；
VAE batch1/fp16、采样bf16及ADM reference不变。raw对raw是主比较，EMA对EMA补充。
同轮新baseline必须重测，不能拿旧52K、旧1K或不同采样协议的FID代替。

| Result / action | Exact command | 状态 |
|---|---|---|
| 三组1K续训＋六套FID/sFID/IS | `bash scripts/places365_official_sit/submit_sra_warm50k_1k.sh` | 待服务器运行 |
| 只做来源/资产预检 | `sbatch --export=ALL,PHASE=precheck scripts/places365_official_sit/slurm_sra_warm50k_1k.sh` | 不训练 |
| 训练失败后恢复 | `sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_warm50k_1k.sh` | 已完成分支核验后跳过 |
| 训练完成后仅评估/恢复评估 | `sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_warm50k_1k.sh` | 已完成评估核验后跳过 |
| 最终仅重新打包 | `sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_warm50k_1k.sh` | 不训练/采样 |
| 本地CPU测试 | `python -m unittest discover -s tests -p 'test_sra_warm50k_1k*.py' -v` | 不替代真实GPU测试 |

若训练任务失败，依赖的eval任务不会自动放行。先处理等待的旧依赖job，再按单阶段命令恢复，
不要反复提交总wrapper。脚本不会擅自取消或重提用户作业。

结束下载最新状态为COMPLETE的一对文件：

```text
results/places365_sra_warm50k_1k_evidence_时间.tar.gz
results/places365_sra_warm50k_1k_evidence_LATEST.json
```

训练阶段结束会先生成TRAINING_COMPLETE包，此时不是最终评估完成。最终包包括新JSON、Top64小统计、
源metadata及来源代码，不包括大型模型/NPZ；大型文件继续留服务器。
SUMMARY同时给raw/EMA的SRA−baseline、Top64−baseline和Top64−SRA三个配对差值。
这是single-seed/10K筛选，不保证转正，不构成统计显著性或原SRA论文的完整复现。

服务器环境记录：Python3.10.13、torch2.1.2、CUDA12.1、Linux glibc2.17、A100-SXM4-40GB。
requirements只记录已安装离线环境，不要求重装。固定全部RNG，仍不宣称跨平台bitwise一致。
Windows本地只做CPU/静态shell检查；真实大权重映射、GPU/VAE smoke和FID等待服务器执行。
