# 固定 50K SiT 教师：h6 学生的 1K 小实验

本轮只做三组，新增独立目录，不覆盖旧实验或论文。不是随机初始化主干，准确说法是“同一 ImageNet 预训练起点的 Places365 0→1000 步微调”。50K 模型仅提供教师目标，它的优化器、类别 embedding 和权重均不装入学生。

| 组 | 学生起点与训练 | 固定教师目标 | 主比较 |
|---|---|---|---|
| baseline | 旧预训练起点，1000步 | 无 | 同轮基准 |
| raw_h10 | 相同，h6对齐 | 50K raw教师 h10，逐图去空间均值，再除以拟合面的单个标量std | 成熟自身特征是否有帮助 |
| top64_h10 | 相同，h6对齐 | 同一中心化h10，经固定Top-64对称ZCA；尾部增益为0 | 截断＋谱拉平目标是否更有帮助 |

首轮不减浅层，不使用 Patch 权重。h6/h10 都是代码的零基 post-block 索引（第7/11个block）。这不是原版SRA，也不是“所有自身教师的指导上限”。

## 与旧白化 DINO 的匹配边界

沿用旧 `places365_teacher_mechanism_serial_v1/PROTOCOL.json` 核验的训练数据、起点和公共代码。SiT-B/2、365类embedding重置、seed0、AdamW lr=2e-5/weight_decay=0、microbatch8×累积32、1000步、原REPA 768→2048→2048→768 MLP/seed12345、负余弦系数0.5，均保持原协议。**旧DINO组在h8，本轮在h6**。教师输入也由干净RGB变为匹配的低噪声latent，不能把与旧DINO的差异只解释为内容优劣。

旧1K协议没有辅助项warm-up或时间门控，本轮也没有，固定系数0.5从第一步启用、全时间段对齐。上一轮续训的200步warm-up、时间门控和残差权重不沿用。关闭这些选项是对齐旧1K协议，不是已经证实它们有害。

同一x0、同一高斯noise、同一实际CFG-drop后的标签。用户的噪声时间sigma_teacher=0.1 sigma_student，对应本项目代码时间 **t_teacher=0.9+0.1 t_student**，不能在代码里直接乘0.1（这里t=0为纯噪声、t=1为数据）。

这轮改变了学生起点、数据规模和训练长度等，不能单独验证“中途插入随机头造成上一轮退化”。旧主干也不是随机初始化。“projector冲击”“尾部是杂波”均保留为待检验解释，不写成已知机制。

## 教师与固定谱变换

教师只读 `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt` 的raw model。检查内部step=50000、baseline标签与metadata。缺失即停止；不改用70K final或EMA。

正式校准只做一次：从同一spc64缓存的student train split无放回选3200行（100×32；原图和hflip可能同选），独立seed9001、同训练时间/CFG分布。对每图h10去空间均值，FP64累计819200个相关tokens的经验协方差。该面板仅来自学生训练划分，但教师在之前50K训练中已见过完整Places365训练缓存，不能称它对学生holdout完全未见。

原始组的std为 `sqrt(trace(Cov(C_d))/768)`，单个冻结标量，保留原始谱；在余弦损失里它会抵消，不是额外有效干预。若改为逐通道std将改变谱，本轮不做。

Top-64按**特征值从大到小**选取，W=V_K diag(lambda_K^-1/2) V_K.T，保持768维输出和原通道坐标系，未选方向增益严格为0。不是PCA坐标输出，也不是频率域band-pass。若第64个特征值数值近零则停止，不静默增益爆炸或更改K。校准后Cov(T)为rank64正交投影矩阵，不是768维单位阵；无token L2归一化，但余弦损失内部仍归一化。

保存完整谱、截断边界间隙、Top64保留方差比例、最大增益、面板行号及矩阵。大方差≠语义，尾部≠噪声。raw与Top64同时改变截断和拉平，若改善，只能先得出该目标变换有效，不能立刻定位哪一部分有效。

## 离线运行

环境沿用已跑通的 `mcr2diff`：Python3.10.13、torch2.1.2、numpy1.26.3；无需安装、下载DINO或联网。沿用已有配套模块和ADM/VAE资产（增量包不是独立完整仓库）。需要spc64 paired cache、旧1K PROTOCOL、旧预训练起点、50K教师与run_metadata、原eval YAML和本地VAE/ADM reference/graph。

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-fixed50k-teacher-1k-upload-2026-10-17.tar.gz
sbatch scripts/places365_official_sit/slurm_frozen_teacher_1k.sh
```

一个A10040G作业内串行执行：前检→三组4步GPU smoke（独立小校准）→正式校准一次→三组各1000步及10K采样评估→打包。24小时是作业上限，不是实测时间承诺。训练本身预计远短于采样评估；真实ETA需服务器日志。GPU使用旧FP32/TF32设置，不承诺跨设备逐位一致。

| 需要的结果 | 可单独运行的命令（同一Python脚本） |
|---|---|
| 检查协议/输入 | `python scripts/places365_official_sit/run_frozen_teacher_1k.py --stage precheck` |
| 固定教师统计 | 上述脚本 `--stage calibrate` |
| baseline训练与评估 | 上述脚本 `--arm baseline --stage all` |
| 原始目标训练与评估 | 上述脚本 `--arm raw_h10 --stage all` |
| Top64训练与评估 | 上述脚本 `--arm top64_h10 --stage all` |
| 汇总 | 上述脚本 `--stage collect` |

正式共享目录 `results/places365_fixed50k_teacher_1k_v1`；三组另加 `_<arm>`，smoke另加 `_smoke`。保存学生final、head及单个覆盖写的latest恢复状态、训练RNG/采样器，不存每个中间大ckpt，也不复制三份教师。**不自动删除任何旧文件或本轮采样数组**；需预留十几至数十GiB（已有教师不计），具体取决于采样与已有中断attempt数。

所有组评估raw学生，10K、seed42、cycle标签、Heun250、CFG1.5前三通道，FID/sFID/IS。以本轮新baseline为主；旧25.365只用于检查近似复现，不强求GPU bit-exact。旧白化DINO21.909为历史h8参照，不是本轮重跑。

只下载 `results/places365_fixed50k_teacher_1k_v1_RESULTS.tar.gz`。包含三组指标/日志/冻结证明、共享矩阵/谱与代码，不含大模型和图像数组。失败后重新提交同一脚本可恢复训练；中断采样会新建attempt重采，避免不完整RNG续采。

## 本地测试

`python -m unittest discover -s tests -p test_frozen_teacher_1k.py`

真实缩小版12层DiT覆盖三组反向传播、噪声/标签配对、冻结、恢复、基线RNG一致和谱性质；本地不生成虚构FID。A100 smoke和完整训练评估需在服务器运行。本轮单seed、10K不支持“显著改善”或指导上限的统计断言。
