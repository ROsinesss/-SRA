# 四模型 layer 2/8 功能测试（2026-10-11）

这是现有服务器项目的增量包。沿用已运行成功的 mcr2diff 环境，不安装或下载任何依赖。
这一轮不训练、不采样新图片，不计算新 FID，不删除权重或旧结果。

## 上传与提交

把 places365-late-function-upload-2026-10-11.tar.gz 上传到项目根目录，执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-late-function-upload-2026-10-11.tar.gz
sbatch scripts/places365_official_sit/slurm_late_function_audit.sh
```

默认一次作业顺序跑完所有单元，使用一张 A100 40G。脚本直接调用环境中的 Python，
不依赖 source activate。24 小时是申请上限，不是运行时间承诺。日志打印每组耗时；
中断后提交相同命令，已经校验完成的单元会跳过。输入或代码改变会停止，避免混用结果。

可选预检查（不需要 GPU）：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/late_function_audit.py --stage precheck
```

可选真实数据小规模测试（独立输出目录，不会充当正式结果）：

```bash
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_late_function_audit.sh
```

## 必须保留的输入

- results/places365_core_weights_v1/train/baseline/checkpoint_final.pt 和 metadata.json。
- results/places365_layer_function_v1/train/{early,late,dual}/ 下的 checkpoint_final.pt、metadata.json、TRAIN_DONE.json。
- results/places365_core_observation_v1/PROTOCOL.json。
- data/places365_geometry_pilot_spc64/ 完整的配对数据与元数据。
- pretrained/dinov2/ 本地源码与 pretrained/dinov2_vitb14_pretrain.pth。
- 之前实验使用的项目 Python 源码、models/ 和环境。

不要求保留 repa/repa_linear 权重、optimizer latest.pt 或 projector_final.pt。
程序内部核验来源以保证续跑一致，不生成或要求用户检查 SHA256 侧文件。

## 实验设计

4 模型 baseline/early/late/dual × 2 扰动层 × 3 时间点 × 2 条件 = 48 个结果单元。
layer 编号与此前代码一致，是 **0-based** 的 blocks[2]/blocks[8] 输出，
对应人类计数第 3/9 个 block。观测层为 blocks[2,5,8,11]。
时间约定 x_t=(1-t)*noise+t*clean，0.1 高噪声、0.9 低噪声。

拟合集每类 16 张 original，测试集每类 1 张固定 heldout original（365 张），
与旧功能测试的测试图及噪声一致。模型权重固定，全部用 raw model，不用 EMA。
教师和隐藏特征先减拟合集中的类别/位置均值，拟合 ridge，再取原始隐藏坐标下
读出矩阵的前 16 个左奇异方向。类别均值在 null 分支也使用真实标签作离线分析，
因此这是类别控制的诊断干预，不能直接当作部署采样算法。

每个单元将该投影分量削弱 5% 或 10%，并使用三个固定随机子空间（7001/7002/7003）
作逐图等 L2 范数对照。所有 token 受干预，读出评分沿用 16 个固定位置。
固定剂量表示投影分量的削弱比例，不是总隐藏状态的 5%/10%；不同模型/层的实际
相对幅度可能不同，输出会完整记录。因此不要只按原始速度变化量对层进行排名。

记录：

- 速度预测 MSE 的逐图配对变化：正值代表削弱后变差。
- 速度输出变化：代表敏感性，本身不说明有益或有害。
- 目标干预减随机干预的配对误差差值。
- 本层及后续层的固定 teacher-residual 读出误差变化。
- 后续各层完整隐藏张量相对变化量（范数变化不是信息量）。
- 零剂量检验、实际干预幅度、随机幅度匹配、子空间基与谱。

读出只在未扰动的拟合集拟合，干预后不重拟合。rank-16 子空间只是对该 ridge 读出
敏感的一组方向，不能被称为全部语义信息。教师读出降低不自动证明信息被删除。
1000 次逐图 bootstrap 区间仅描述这些固定模型、测试图和固定噪声下的采样不确定性，
不代表训练 seed 不确定性，不进行多重比较显著性宣称。
空间传播范数的下降也不等于信息被抹除。smoke 每类仅拟合 2 图、测试前 8 图，不能作研究结论。

## 输出与下载

成功日志会显示：

```text
[download] .../results/places365_late_function_v1_RESULTS.tar.gz
```

只下载这个包到本地 results。包里含 PROTOCOL.json、environment.json、48 个逐图结果、
SUMMARY.json、summary.csv、源码与本说明，不含大权重或图片。服务器上的原模型不变。
每个结果写完后有 DONE 标记，汇总打包会检查全部 48 个单元。

如果只需要重新收集已完成结果：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/late_function_audit.py --stage collect
```

## 环境与本地 smoke

服务器已知环境是 Python 3.10、torch 2.1.2、numpy 1.26.3、timm 1.0.27；
依赖项目根目录 requirements.txt 及此前已经修复好的离线环境。本包不改变环境。
实际 Python/torch/CUDA/GPU 记录在 environment.json。TF32 沿用旧实验，
不承诺不同 GPU/软件版本逐 bit 一致。

本地合成小型 SiT 测试（无需教师下载或真实数据）：

```bash
python -m unittest tests.test_late_function_audit -v
```

本轮先回答现有模型的功能问题。新训练 layer sweep、多 seed 和完整采样扰动留待结果后决定。
