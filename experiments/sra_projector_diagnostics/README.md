# SRA 投影头适配与教师目标漂移：短程检查

这是一轮内部机制排查，不修改论文、不覆盖历史实验，也不承诺生成收益。
只检查随机投影头的适配与教师目标尺度/方向变化，不扩展到教师内容假设。
**不生成图片、不采样、不测 FID/sFID/IS，不做梯度修正规则。**

## 上传、解压、提交一个任务

将 `sra-projector-diagnostics-upload-2026-10-20.tar.gz` 上传至服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-projector-diagnostics-upload-2026-10-20.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh
```

服务器不需要联网，不安装依赖，不用 `source activate`；脚本使用原 mcr2diff 环境的
绝对 Python。无需手动 SHA256；代码、缓存和预训练身份由脚本内部自动核查。
一个 A100 作业串行完成全部阶段。旧模型和结果完全保留。

| Output / result | Command（项目根目录） | 当前说明 |
|---|---|---|
| 全流程诊断与证据包 | `sbatch scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh` | 待服务器执行 |
| 只预检＋GPU smoke | `STAGE=smoke sbatch --export=ALL scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh` | 不跑400步，不产生FID |
| 只拟合head及门控 | `STAGE=prepare sbatch --export=ALL scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh` | 若留出验证未改善，停止主干重放 |
| 重新收集已有结果 | `STAGE=collect sbatch --export=ALL scripts/places365_official_sit/slurm_sra_projector_diagnostics.sh` | 不生成新训练指标 |
| CPU真实小模型测试 | `python -m unittest discover -s tests -p test_sra_projector_diagnostics.py -v` | 非A100、非真实数据效果验证 |

## 实验在做什么

### 1. 冻结主干与教师，只拟合原投影头

共同起点仍为 ImageNet 预训练权重；365类表按既有流程重置并复制null类别，教师完整同步。
这不是从零训练主干，也不是接着上一轮1000步继续训练。

- head仍为原官方768→1536→768两层MLP，不换结构。
- 每类选择1张训练原图、1张留出原图，分别365张，无flip副本交叉。
- 同图同Gaussian噪声，学生sigma均匀采样，教师sigma减小[0,0.2]内偏移并截断。
  对每张图固定一组特征对，训练/验证使用不同随机种子。
- 先用冻结主干和教师提取h2与h7，保存为CPU FP32特征；随后200次更新只训练head，
  batch8，AdamW lr1e-4/clip1，Smooth-L1 beta0.05，不使用0.2系数缩小该预拟合loss。
- head最终权重用于下一阶段，不按验证集挑选“最佳步数”。
- **门控**：独立验证的最终Smooth-L1须比初始降低至少1%，才进入主干比较。
  这是预先设定的工程筛选阈值，不是统计显著性标准或生成收益标准。
- 验证不通过会输出 `STOP_PREFIT_GENERALIZATION` 并打包已有结果，
  不继续消耗三组主干训练预算。此时作业正常退出，不是程序崩溃。

### 2. 三组各400步短程联合训练

| 组别 | 投影头起点 | 反向目标 |
|---|---|---|
| baseline | 原随机head，但不参与反向 | 纯FM |
| random | 原随机head | FM＋升温SRA |
| prefit | 上一步仅head拟合后的参数 | 与random完全相同 |

三组的初始主干与教师完全相同；prefit组只替换**学生的head**。
教师的head不替换，它在教师eval特征路径中本来就不使用。每组重新创建Adam，
不带入head预拟合的优化器状态。预拟合不改变主干、教师或联合训练的RNG。
不让prefit组多获得任何主干训练步数。

其余保持上一轮设置：seed0、global256=micro8×32、lr1e-4、clip1、FP32/TF32关闭/math SDPA；
教师EMA0.99，每个完整优化步后更新一次；student第3块h2、teacher第8块h7；
原官方SRALoss与噪声偏移；第1步系数0、第200步0.2，之后0.2。
baseline也计算未使用的辅助诊断以保持随机抽样顺序，但反向严格只有FM，head grad=None。
没有加入固定教师、慢EMA、cosine训练组或新门控规则。

### 3. 用固定输入检查，而不是拿不同batch的loss猜原因

另选32张**不用于head拟合、head门控验证或主干训练**的原图，来自均匀选取的32个场景类。
每张图分别测sigma=0.1/0.3/0.5/0.7/0.9；相同图在各噪声下复用相同epsilon与显式类别mask。
探针教师偏移固定0.1，仅作为描述性测量；训练仍用原来的均匀随机偏移。
默认每20步测量一次，并记录0/1/2/199/200/201等边界。

每个整体和噪声分箱记录：

- 留出速度MSE，目标为native时钟的clean−noise。
- P(h2)、学生原始h2、学生h7、教师h7的对齐误差、范数、RMS、逐图空间方差、方向余弦。
- 对齐用的原始Smooth-L1；另测单位化方向误差，但**不更改训练loss**。
- MSE的径向/方向分解。这个恒等式针对平方误差，**不是Smooth-L1的分解**。
- 同一输入下相邻记录点教师h7的相对L2、范数比、方向变化，以及学生/投影/速度变化。
- 教师自身在较低噪声上的速度MSE，显式标注lower_noise，不与学生当作同噪声优劣比较。

统计使用全部256个token；为缩小断点文件，特征漂移参照只保存固定均匀16个token，
速度漂移保存完整输出。日志明确记录上次探针步数及间隔，不能将1步和20步的变化量直接比较。
零范数情况下未定义的比值/余弦写null，不伪造为0或产生NaN。
探针关闭随机dropout并使用预先固定的null标签，恢复各子模块模式，不消耗训练RNG。

## 如何理解结果

- prefit比random留出速度误差更小、且更接近baseline：支持投影接口适配有影响；
  仅有更低对齐loss而速度不改善，不支持把它当作主要原因。
- 教师范数上升而方向基本稳定：提示检查尺度问题；方向也明显移动：提示目标在变化。
  **目标变化本身不证明它导致质量下降**，正常学习也会改变表示。
- 不因本轮漂移记录直接宣布快EMA错误，也不据此马上换cosine或冻结教师。
  只有量到具体异常后，才讨论单独的策略对照。
- 这是单seed、小固定探针、400步诊断，既不能代替最终FID，也不能解释原论文全部收益。
  不做显著性承诺；prefit验证集用于门控，最终速度监测另用独立图像。

## Data / 仅依赖服务器已有文件

Dataset: Places365. All inputs are existing offline local files listed below;
no data download is performed. 原图/flip cache已在先前数据准备步骤生成。

- `pretrained/disploss_checkpoints/sit_b2_disploss.pt`：同一预训练文件，内部核查身份。
- `data/places365_geometry_pilot_spc64/`：DONE、固定latent、labels、source_rows及既有rgb文件。
  分组划分seed1729，训练40880行、留出5840行。latent已含0.18215缩放，不重复乘。
- 现有官方SRA、快EMA实验的代码依赖，列在PROJECT_SOURCES.json，仅核查不覆盖。
- **不要求上一轮final权重、DINO、VAE解码模型、ADM reference或Inception graph。**
  旧VAE已经用于生成cache，本轮不会再运行VAE或TensorFlow评估。

requirements列出既有离线环境，不是要求重新安装。生产入口固定Python/NumPy/torch/CUDA/
sampler种子，Slurm在Python启动前设置PYTHONHASHSEED=0；不保证跨CUDA/硬件逐位一致。

## 耗时、存储与恢复

联合训练总计1200次全局更新；上一轮同机约3.8秒/步，纯训练约1.3小时只是参考。
固定探针含CPU双精度统计、特征提取与head预拟合，实际还需额外时间；申请8小时，
不是保证8小时用完或一定完成。首轮日志可用于进一步估时。

建议预留约10GiB新空间：冻结特征缓存约1.1GiB，三组各一个滚动latest（含raw/EMA/Adam/
RNG/sampler/漂移参照），以及小head和JSON日志。不堆积完整中间checkpoint，
但保留三组最后的rolling latest以便恢复。本脚本不自动删除旧权重或任何旧结果。

新目录：`results/places365_sra_projector_diagnostics_v1/`。
相同sbatch命令重新提交会校验协议和源码，跳过已完成阶段，从最近100步断点恢复；
未完成的最近部分可能重跑。固定探针参照随断点保存，warmup不重新开始。
改输入、源码或参数不能复用旧收据，应使用新版本/运行键。

结束后只下载：

```text
results/places365_sra_projector_diagnostics_evidence_时间.tar.gz
results/places365_sra_projector_diagnostics_evidence_LATEST.json
```

证据包包含配置、源码、head拟合曲线、三组固定探针记录、完成收据和约9MB的prefit head，
不包含巨大的主干权重、特征缓存或图片。SUMMARY提供三组末步留出MSE和配对差值，
不会自动把某个差值写成已证明的因果机制。收到结果后再验收和解释。
