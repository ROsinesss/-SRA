# 三组小实验 v2：压缩包上传 + Slurm（2026-10-06）

比较 baseline / REPA-adapted / 局部教师关系约束。每组1000 optimizer steps、生成10,000张，单张A100依次运行。同数据、初始化、预算。旧全量baseline不能代替本次baseline。仅用于初筛，不是论文最终结果。

## 审查后的重要修改

旧采样器优先EMA。EMA=0.9999在1000步后仍有约90.5%初始化权重系数，可能掩盖短训练差异。v2预先固定三组都用当前 **model（非EMA）** 评价；导出只含选定权重的采样文件，避免被旧采样器改选EMA。训练照常保存完整model、EMA、优化器等。不得事后挑选model/EMA中更好值，不直接与旧50K/EMA指标比较。

新目录 `results/places365_geometry_pilot_v2/` 不覆盖旧实验。内部缓存/配置签名仍用于防错配和误续跑，不要求手工SHA256检验，不再输出供用户下载的sha256文件。

## 1. 上传完整离线包、检查环境（服务器不联网）

上传 `places365-geometry-pilot-OFFLINE-2026-10-06.tar.gz` 至项目根目录。已含实验代码、固定版本DINOv2源码及官方权重，无需再传之前的小代码包。它依赖服务器现有工程/环境，不包含Python离线安装包。

```bash
cd /path/to/mcr2diff_project
conda activate mcr2diff
tar -xzf places365-geometry-pilot-OFFLINE-2026-10-06.tar.gz
bash -n scripts/places365_official_sit/slurm_prepare_geometry_pilot.sh
bash -n scripts/places365_official_sit/slurm_places365_geometry_pilot.sh
bash scripts/places365_official_sit/setup_geometry_pilot_teacher.sh
```

`setup_geometry_pilot_teacher.sh` 现在只检查离线上传的文件、Python版本、依赖和实际import/API，不再下载或安装。成功状态 `READY_FOR_PREPARE_AND_GPU_SMOKE`。失败则停止并下载 `results/geometry_pilot_offline_environment.json`，据服务器实际Python/Linux平台在本地准备匹配的wheel，不可传Windows wheel去Linux安装，也不盲目升级Torch/CUDA。

教师固定commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`，权重346,378,731字节。本地已实际严格加载并运行CPU前向，输出(1,256,768)且全有限、参数冻结。未将其称为服务器GPU测试。完整包来自官方源码/权重地址，记录于 `pretrained/dinov2/OFFLINE_TEACHER.json`。没有.git目录，训练无需git。

源码和权重在联网本机由 `python scripts/build_geometry_pilot_offline.py` 下载、验证、打包。只在联网本地执行这个builder；服务器执行的两个Slurm脚本及setup检查脚本都不下载。

## 2. 准备配对子集（CPU作业）

```bash
sbatch scripts/places365_official_sit/slurm_prepare_geometry_pilot.sh
```

每类64张原图，共23,360张；原缓存含hflip时46,720行。RGB来自原parquet，latent直接复制旧缓存，不重新VAE采样。新缓存 `data/places365_geometry_pilot_spc64/` 约9GiB。检查原始行序、全量标签、翻转对应和总行数。

等待日志 `[done] paired cache:`，再提交GPU作业。完整缓存校验后跳过，不完整缓存保留现场并报错。

## 3. 一次GPU排队完成后续全部阶段

```bash
sbatch --export=ALL,STAGE=all scripts/places365_official_sit/slurm_places365_geometry_pilot.sh
```

依次 smoke → train → eval → collect，任一失败即停止后续。

| 阶段 | 实际内容 |
|---|---|
| smoke | 三组各2步，microbatch8，真实教师/SiT，独立目录 |
| train | 三组各1000步，microbatch8 × accum32 = 有效batch256 |
| eval | 各10K采样与FID/sFID/IS，Heun250、CFG1.5、sample seed42、model权重 |
| collect | 打包配置、训练日志、评价协议/指标和缓存manifest，不打包权重和样本 |

layer=2沿用zero-based编号，REPA系数0.5、relation系数1.0；FP32+TF32，lr2e-5，class dropout0.1；时间从噪声到数据，target=x1-x0。系数是初始配置，不宣称已匹配梯度强度。梯度比/夹角仅测选定层特征，不是全模型参数梯度。

教师冻结且eval。构造投影头/教师后恢复公共RNG，保持各组采样、噪声、时间和class dropout随机流可比。保存sampler/RNG/优化器用于续跑，不承诺GPU位级确定性。

关系原型使用16×16网格480条横竖邻接边，无自配对；通道归一化后比较学生/教师余弦关系MSE。不是sREPA或SPARE完整复现，不是已经确定的新方法。

建议本轮预留约70GiB新空间，包括配对缓存、smoke/训练checkpoint、采样模型、NPZ及PNG；实际以运行记录为准。不缓存全量教师tokens、不自动删除旧数据。36小时是GPU作业上限，不是耗时承诺。

## 4. 进度、失败、下载

```bash
squeue -u "$USER"
tail -f "$(ls -t slurm-*.out | head -n 1)"
```

Ctrl+C只退出日志。失败请提供本次.out/.err，不盲目重复提交。可用STAGE=smoke/train/eval/collect重提指定阶段，完成条件要先核对配置签名。中断采样会使用新attempt，不从旧PNG续接随机序列。改变代码/数据/超参数须用新RUN_KEY。

成功后日志打印两个下载文件，放到本地results：

```text
results/places365_geometry_pilot_v2_evidence_时间戳.tar.gz
results/places365_geometry_pilot_v2_evidence_LATEST.json
```

模型、NPZ、配对缓存留服务器，暂不删除。

## 已测与未测边界

本地tiny SiT的CPU/CUDA反向和恢复测试不是服务器真实DINO/parquet/ADM端到端测试。预检会检查ADM/VAE路径以及评价/采样入口依赖。环境版本写入训练metadata，沿用现有服务器环境，不强制重装。

旧原图缓存没有逐图像哈希，标签/行序检查无法排除历史同类图像替换。独立验证图的速度诊断、外部场景分类器评价尚未接入本次闭环。relation_shuffle和latent_relation不是默认运行项，先看三组结果再决定。
