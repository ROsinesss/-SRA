# Places365 表示约束小实验（2026-09-28，历史说明）

**2026-10-06 更新：执行请使用 `README_geometry_pilot_v2_zh.md`。本文的网页粘贴提交、v1目录、默认EMA评价和三个下载文件说明已被v2替代。**

本版本用于验证配对数据、训练方法和生成趋势；不是新方法声明或论文最终比较。默认三组依次运行，只占一张 A100：baseline、REPA-adapted、局部教师关系约束。

## 1. 与旧实验的关系

服务器项目根目录沿用：

```text
/path/to/mcr2diff_project
```

本次采用每类 64 张原图的固定平衡子集，共 23,360 张原图；若旧缓存包含 hflip，则配对缓存共 46,720 行。RGB、原 latent、标签一起保存，约需 9 GiB，建议至少留 12 GiB。数据来自原 parquet，latent 直接复制原缓存，避免重新 VAE 采样导致错配。

**旧 baseline 是全量训练，不能当成本子集的匹配 baseline。** 本次新训一个 baseline。默认 1,000 optimizer steps（有效 batch 256），三个方法同预算。之所以没有直接使用原计划的 10K steps：小子集的 10K steps 会重复访问原图约 110 次，容易把小实验变成过拟合试验。1K steps 只作初筛，阴性结果不能证明方法无效。

最终每组采样 10,000 张；“训练 1K steps”与“采样 10K 张”是两件事。pilot 结果不能直接与旧 50K 指标比较。

## 2. 需要新上传哪些文件

将以下文件上传到服务器项目中相同位置（无需压缩包）：

```text
scripts/places365_official_sit/geometry_pilot.py
scripts/places365_official_sit/prepare_places365_geometry_pilot.py
scripts/places365_official_sit/train_places365_geometry_pilot.py
scripts/places365_official_sit/run_places365_geometry_pilot.py
scripts/places365_official_sit/slurm_places365_geometry_pilot.sh
scripts/places365_official_sit/setup_geometry_pilot_teacher.sh
scripts/places365_official_sit/README_geometry_pilot_zh.md
tests/test_places365_geometry_pilot.py
```

原工程已有的 `models/dit.py`、旧训练 helper、parquet preparation helper、采样器、ADM evaluator 和 config 继续使用。新脚本不覆盖旧实验目录。

默认读取：

| 内容 | 相对项目根目录的路径 |
|---|---|
| 原 latent 缓存 | `data/places365_train_latents_official_hflip/` |
| 原 parquet | 从上述 `metadata.json` 的 `source` 读取，已有记录为 `data/places365/PLACES365` 对应绝对路径 |
| 初始化 | `pretrained/disploss_checkpoints/sit_b2_disploss.pt` |
| VAE | 现有 `configs/places365_sitB2_official_eval.yaml` 中的路径 |
| ADM reference | `data/adm/places365_val256_adm_reference.npz` |
| Inception graph | `data/adm/classify_image_graph_def.pb` |
| 新配对缓存 | `data/places365_geometry_pilot_spc64/` |
| 新结果 | `results/places365_geometry_pilot_v1/` |

## 3. 一次性准备教师（新增依赖）

教师使用官方 DINOv2 ViT-B/14，冻结参数。源码固定到 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`（官方 main 的 2026-06-03 commit）；训练只从本地加载，GPU 作业不联网下载。

在可联网的登录/传输节点执行：

```bash
cd /path/to/mcr2diff_project
bash scripts/places365_official_sit/setup_geometry_pilot_teacher.sh
```

它下载：`pretrained/dinov2/` 和 `pretrained/dinov2_vitb14_pretrain.pth`。不安装 Python 包、不修改现有不同版本的 DINOv2 checkout。服务器不能联网时，把脚本中的官方代码版本和权重下载到别处，再上传到这两个位置。

沿用 `mcr2diff` 环境，不重新安装 Torch/CUDA。需要 `pyarrow`、`timm`、`Pillow`、`numpy`、`PyYAML`，以及原采样评价依赖。先检查：

```bash
source activate mcr2diff
python -c "import torch,numpy,timm,PIL,yaml,pyarrow; from timm.layers.pos_embed import resample_abs_pos_embed; print(torch.__version__,timm.__version__,pyarrow.__version__)"
```

本地测试版本：Torch 2.5.1+cu121、timm 1.0.14、numpy 2.1.3、Pillow 11.0.0、PyYAML 6.0.2。真实 parquet 遍历需要服务器已有 pyarrow；若缺失，可在该 conda 环境安装 `pyarrow==18.1.0`。不要使用旧脚本明确拒绝的 `pyarrow==19.0.0`。没有自动修改用户环境。

## 4. 怎么提交：使用同一个短 Slurm 文件

打开 `slurm_places365_geometry_pilot.sh`，修改其中这一行，然后把完整脚本粘贴到网页提交窗口。五个阶段先后执行，每阶段完成后再提交下一阶段；无须同时排三个 GPU 作业。

### 第一次：准备配对缓存

改成：

```bash
STAGE="prepare"
```

这个阶段不做训练，主要顺序读 parquet；不需要 GPU，也可以直接在平台允许的数据处理节点运行：

```bash
python scripts/places365_official_sit/run_places365_geometry_pilot.py --stage prepare
```

成功标志：`[done] paired cache:` 和 `data/places365_geometry_pilot_spc64/DONE.json`。脚本逐行核对整个 parquet 的标签顺序、原图/翻转行关系和总行数。原旧缓存没有逐图像哈希，所以不能仅靠新检查证明原始 parquet 自生成缓存以来从未被同类别替换；本轮记录这一 provenance 限制。

已有完整缓存会校验哈希并跳过；不完整缓存会报错并保留现场。中途失败时不要盲目覆盖，先查错误，或用 `--paired-dir` 指定新的空目录重做。

### 第二次：真实 GPU smoke

```bash
STAGE="smoke"
```

三组每组只跑两步，使用 microbatch 8、accum 1。输出在 `.../smoke/`，与正式训练分开。这一步验证 DINOv2 加载、配对数据、显存及训练反向。所有组出现 `[done] ...checkpoint_final.pt` 后再继续。

若 DINOv2 缺失或训练配置不匹配，预检会在长训练开始前报错。每个阶段开始时完整核验一次配对缓存 SHA256，读取约 9GiB 需要一定时间；同大小内容修改也会被拒绝。smoke 使用与训练相同 microbatch，所以比只在 microbatch 1 上测试更能检查显存；真实运行速度仍应以日志为准。

### 第三次：三组顺序训练

```bash
STAGE="train"
```

默认依次 baseline → repa → relation，每组 1K steps，microbatch 8 × accum 32，有效 batch 256。学习率 2e-5，FP32+TF32，EMA 0.9999，class dropout 0.1，线性 flow 路径与旧工程一致。block 索引沿用旧代码的零起始定义（`layer=2`），不等同直接复制 REPA 的 encoder-depth 数字。

REPA 系数 0.5 来自官方训练入口默认值，但不是 Places365 上已优化的值。关系损失系数 1.0 是起始值，两种 loss 数值不可直接比强弱。日志记录 feature-level 辅助梯度/主任务梯度比例和夹角，可用它发现干预过强/过弱；这不是全模型参数梯度的保证。

每 250 步存 checkpoint，包含模型、EMA、投影头、优化器、sampler 和 Python/NumPy/Torch RNG。重提相同配置会恢复或验证后跳过；改变系数、步数、精度、数据或代码必须换 `RUN_KEY`。从中间恢复会备份旧日志，并去除恢复点后的过期行。

### 第四次：10K 采样和 ADM 评估

```bash
STAGE="eval"
```

三组顺序完成。Heun-250、CFG 1.5、sample seed 42、旧工程 cfg_channels=3、10K样本、cycle labels（第 i 张请求类别 i%365）。每组输出 FID/sFID/IS 和评价协议。数据/训练/采样配置、checkpoint、VAE 和参考文件进入签名，避免误用旧结果。

采样中断时不直接继续旧 PNG 目录，因为旧采样器不恢复 RNG。重提会使用新的 attempt 子目录，保证完整采样可比。旧失败 attempt 保留，验收后可人工清理。

新代码暂未实现独立验证图上的速度诊断或外部场景分类器评价，不把训练子集的留出部分称作泛化验证。这里的可运行闭环是训练 → 生成 → ADM 指标；下轮应补真实 validation 数据协议，再进入正式结论。

### 第五次：收集

```bash
STAGE="collect"
```

日志打印三个 `[download]` 文件：

```text
results/places365_geometry_pilot_v1_evidence_时间戳.tar.gz
results/places365_geometry_pilot_v1_evidence_时间戳.tar.gz.sha256
results/places365_geometry_pilot_v1_evidence_LATEST.json
```

只下载这三个。包含训练 metadata/log、配对缓存 manifest、评估协议及指标。不打包 checkpoint、RGB cache 或生成 NPZ。

## 5. 额外对照（默认不运行）

- `METHODS="relation_shuffle"`：教师图像对应循环错位，其他条件不变。是内容对应消融，不代表已经匹配梯度强度。
- `METHODS="latent_relation"`：用 clean latent 2×2 patch 的局部相似关系作为目标，不用 DINOv2。它只实现图内邻接关系 MSE，**不是 SPARE 完整方法的复现**（SPARE 还包含跨图关系、KL 分布匹配等）。
- 层改成 5 或调系数时，用独立 `RUN_KEY`，并为 REPA 匹配相同的调参机会。
- 扩到 10K训练步时也用新 run key；当前协议不允许把 1K终点当“已完成10K”。

## 6. 如何理解结果

REPA 是有原论文正向证据的基线，不能预先保证在本项目出现正结果。D&D 在原论文同样有正结果，本地微调负结果是设置依赖的证据。小子集三组训练解决的是实现与初步趋势，不是复现 ImageNet 全量 benchmark。

调研已发现 iREPA、sREPA、SPARE 与空间/关系方向很接近，因此关系原型只能暂作对照工具。方法创新应在完成现有正结果方法核查之后确定，详见 `paper-workspace/research/geometry-pilot-literature-and-design-2026-09-28.md`。
