# 残差目标的最小拆解：Top-64 与不白化

新增两组，旧 baseline/SRA/全768软白化均不修改、不重训。
学生h2、官方两层投影头、Smooth-L1、同一预训练初始化与1K步底座保持不变。
这是内部离线小实验，不是投稿包；新指标尚未产生，不承诺收益。

## 上传、解压、一次提交

将 `sra-residual-ablation-upload-2026-10-21.tar.gz` 上传到服务器项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-residual-ablation-upload-2026-10-21.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_residual_ablation.sh
```

单张A10040G串行：旧对照校验→Top64 GPU smoke/1K训练/raw与EMA各10K评估→
不白化组 GPU smoke/1K训练/raw与EMA各10K评估→五方法合并对比。
两组各自从同一ImageNet预训练起点独立初始化，不是从已完成全768模型继续训练，
也不是让不白化组接着Top64权重训练。每组seed0，初始化、样本与RNG协议配对。
不联网、不装库、不需要人工SHA检查，也不会清理任何旧文件。

## 改什么，不改什么

三组均从同一低噪声EMA教师的一次前向提取零基h10/h2，
逐图去空间均值，使用同一在线岭回归算子得到 `R=Cd−Cs A`。

| 条件 | 残差之后的变换 | 执行方式 |
|---|---|---|
| 全768软白化 | `W=V diag((lambda+0.05)^−1/2) V.T`，全部方向 | 已完成，严格复用 |
| Top64软白化 | 最大64个特征值的增益仍为 `(lambda+0.05)^−1/2`，其余置0 | 新训1K |
| 不白化 | `W=I`，直接使用残差R | 新训1K |

Top64是主成分子空间，不是原始前64个通道。输出仍768维，对称矩阵回投原坐标，
官方投影头结构不变。保留epsilon0.05，**没有额外改为无正则的严格白化**。
不白化组也不加std缩放、L2、Patch权重或其他补偿。

其余设置同已完成全768：

- Dataset: Places365 spc64 paired cache；23,360 originals /46,720 variants。
  相同原图级划分seed1729，train40,880/valid5,840行，无新数据下载。
- ImageNet预训练SiT-B/2迁移，非随机主干；365类别初始化、null复制及teacher136状态同步不变。
- seed0，1000次optimizer updates，global256=micro8×32。
- AdamW lr1e-4、betas.9/.999、eps1e-8、wd0、clip1；FP32、TF32关闭、math SDPA。
- 学生h2，官方768→1536→768两层头，Smooth-L1 beta0.05。
- lambda(k)=0.2*min((k−1)/199,1)，首步FM-only，无head梯度/Adam状态；第200步满权重。
- 同一clean、Gaussian noise、实际CFG-drop标签及RNG抽样顺序。
  teacher sigma=clamp(student sigma−0.2U,0,1)，不是0.1倍或cap0.2。
- teacher EMA0.99，每global update一次；ss/sd/dd全token矩EMA0.95。
  第1步及每50步刷新A/W，当前loss使用上一完成变换。
- ridge_actual=.01*trace(ss)/768；Top64白化epsilon.05。
- 无Patch权重、token归一化、时间门控、固定50K教师或投影预拟合。
- raw主要、EMA补充；每组各10K、seed42、Heun250、CFG1.5前三通道、cycle标签，
  相同VAE/ADM参考/Inception图。

## 复用门禁和输入

服务器保留以下已有离线输入：

```text
pretrained/disploss_checkpoints/sit_b2_disploss.pt
data/places365_geometry_pilot_spc64/
pretrained/sd-vae-ft-ema/
data/adm/places365_val256_adm_reference.npz
data/adm/classify_image_graph_def.pb
results/places365_sra_fast_ema_1k_v1/            # 旧baseline/SRA小JSON链
results/places365_sra_residual_target_1k_v1/    # 全768小JSON链及train/sra/statistics.pt
```

需要现有51份项目源码依赖原样存在，上传包只新增文件，不覆盖它们。
完整配置/环境/缓存/初始化/训练日志/评估回执必须匹配；不匹配立即停止，无猜测或自动补跑。
旧checkpoint及NPZ不参与新训练，也不要求重读；其历史文件链接仅JSON回执校验。
全768的statistics.pt需要实际保留，用于最终矩阵/尺度比较。

## 最小拆解会输出什么

最终SUMMARY收集 baseline、SRA、全768、Top64、不白化共五方法的raw/EMA指标，
分别计算新组相对baseline/SRA/全768，以及Top64相对不白化的FID/sFID/IS差值。
还收集三种残差目标的最终统计矩阵及目标协方差trace、有效秩和谱范围，便于验收。
这些是分别训练后的EMA统计，不是同输入的功能干预实验，不能单靠它们识别因果机制。

- Top64 vs 全768：检验保留epsilon不变时，截断残差谱的实际效果。
- 不白化 vs 全768：检验完整软白化相对未缩放残差的整体作用，包含目标尺度改变。
- Top64 vs 不白化：同时改变截断与尺度，不能视为单独某项机制的证明。
- 三者减浅层均开启，**本轮不隔离减浅层本身的作用**。

同lambda不代表同辅助梯度强度，不能把改善直接解释为“尾部全是噪声”或“纯拓扑提取成功”。
单seed/1K/10K是方向筛选，不自动扩展多seed，不作显著性承诺。

## 运行、存储与结果命令

| Output / result | Command | 当前状态 |
|---|---|---|
| 两组新raw/EMA FID/sFID/IS及最小拆解汇总 | `sbatch scripts/places365_official_sit/slurm_sra_residual_ablation.sh` | 待服务器执行 |
| 仅检查离线输入及旧对照 | `STAGE=precheck sbatch --export=ALL scripts/places365_official_sit/slurm_sra_residual_ablation.sh` | 不训练 |
| 已完成后仅重新打包 | `STAGE=collect sbatch --export=ALL scripts/places365_official_sit/slurm_sra_residual_ablation.sh` | 不训练、不采样 |
| 本地小模型测试 | `python -m unittest discover -s tests -p 'test_sra_residual_ablation*.py' -v` | CPU smoke，非FID复现 |

新目录 `results/places365_sra_residual_ablation_1k_v1/`，子目录`top64/`和`residual_only/`，
每个内部`train/sra`仅为兼容原评估器存储槽，metadata显式记录实际mode，不混用旧SRA。
保留两组final、各一个滚动latest（含Adam/RNG/sampler/统计）、statistics和raw/EMA采样。
不堆积中间大模型、不自动删除。建议至少预留30GiB含临时写入，不是个人quota检查。
本轮需2K训练更新和4次10K生成评估；24h为Slurm申请上限，不是实测ETA。
失败后重提同命令，训练从匹配的滚动断点恢复；采样沿用旧attempt策略，不拼接未知采样RNG。

最终仅下载：

```text
results/places365_sra_residual_ablation_evidence_时间.tar.gz
results/places365_sra_residual_ablation_evidence_LATEST.json
```

证据包含新日志、全部指标、三种残差目标统计、旧对照JSON链和源码；不含大模型/图片。
服务器Python3.10.13/torch2.1.2及既有环境沿用，requirements只记录，不要求安装。
本地CPU测试不替代服务器A100 smoke/真实训练/最终FID验收。
