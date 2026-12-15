# 自身残差软白化：只替换 SRA 的教师目标

用户已确认：学生仍在h2，原官方768→1536→768两层投影头和Smooth-L1不动。
这不是继续修SRA，而是新增一个教师目标配方，与已经完成的baseline/SRA比较。
不修改旧源码、旧结果或论文。**本实验尚无新生成指标，不承诺收益。**

## 上传、在线解压、提交

把 `sra-residual-target-upload-2026-10-20.tar.gz` 上传到服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-residual-target-upload-2026-10-20.tar.gz
sbatch scripts/places365_official_sit/slurm_sra_residual_target.sh
```

一个A10040G作业内串行：严格检查旧对照→真实GPU smoke及VAE解码→**仅新组训练1000步**→
raw/EMA各10K采样及ADM FID/sFID/IS→打包三组比较。无需联网、装库或手动哈希检验。
旧baseline/SRA不重训；若旧对照无法核验则停止，不猜测、不静默替换、不自动补跑。

## 这一组具体改变什么

旧SRA目标：低噪声EMA教师h7原始tokens。

新目标：同一个EMA教师、同一次前向，取h10深层与h2浅层，均为零基post-block。

1. 每张图分别去空间均值：Cs=H2−mean_space(H2)，Cd=H10−mean_space(H10)。
2. 用完整global batch的所有teacher tokens累积population ss/sd/dd二阶矩，统计EMA0.95。
3. 岭回归 A=solve(ss+ridge_actual I,sd)，ridge_actual=0.01*trace(ss)/768。
4. R=Cd−Cs A，Cov(R)=dd−sd.T A−A.T sd+A.T ss A。
5. 对称软ZCA：W=V diag((max(eigenvalue,0)+0.05)^−1/2) V.T，T=R W。

统计采用FP64，A/W在第1个完整更新结束时首次建立，之后每50步刷新。
**当前更新始终使用上一已完成的A/W**；所有32个microbatch完成后，统计只更新一次。
首步SRA系数本来就是0，因此只反传FM并收集统计；不会用未初始化目标误导学生。
后续不是每步eigh，不存逐patch特征，不额外做一次教师前向。
与无辅助baseline相比仍有教师前向和统计/矩阵开销，不能说零额外成本。

不加L2/token归一化、Patch能量权重、Top-K、门控、固定50K教师或投影预拟合。
软白化不是严格单位方差，岭残差也不保证严格正交或“纯语义/空间拓扑”。
这里同时换了教师层和目标加工，若有收益，只能先说整套目标管线有效，
不能单独归因于减浅层或白化。目标尺度也会变化，不宣称辅助梯度强度被匹配。

## 所有其余训练/评估设置保持同一底座

- ImageNet预训练的SiT-B/2迁移，不是随机主干；365类表初始化、null复制及教师136状态同步同旧组。
- Dataset为同一Places365 spc64 paired cache，按原图划分，train40880/valid5840行。
- seed0、1000次optimizer更新、global256=micro8×32。
- 原官方SRALoss、student h2、官方两层head、Smooth-L1 beta0.05、系数上限0.2。
- lambda(k)=0.2*min((k−1)/199,1)：首步0、第200步0.2；零系数时FM-only，head无Adam状态。
- 同一clean latent、Gaussian noise、实际CFG-drop标签、相同RNG抽样顺序。
- student sigma均匀[0,1)，teacher sigma=clamp(sigma−0.2U,0,1)。没有另换成0.1*sigma或cap0.2。
- native模型r=1−sigma，velocity为clean−noise；原loss的clock wrapper与原采样器不改。
- AdamW lr1e-4、betas0.9/0.999、eps1e-8、weight_decay0、clip1；teacher EMA0.99，每次全局更新后一次。
- FP32、TF32关闭、math SDPA；记录环境及来源。不保证跨硬件/版本逐位一致。
- raw学生主要比较、EMA补充；各10K、sample seed42、Heun250、CFG1.5前三通道、cycle标签。
- 同VAE/ADM reference/Inception graph，原采样/评估源码不动。

内部沿用旧评估器允许的`train/sra`存储槽，但目录是**新run**，
metadata显式记为`method=residual_whitened_h2`，SUMMARY中叫`residual_model/ema`。
不是把历史SRA改名、覆盖或混用。

## 为什么可以复用旧对照

只读旧目录 `results/places365_sra_fast_ema_1k_v1`。
将旧PROTOCOL与当前未改的fast-EMA配置完整比较（数据、起点、超参、源码及环境），
核对共同初始化、208条日志、训练/四套评估JSON收据、原始指标和汇总。
旧大权重和NPZ不参与本轮计算，故不要求它们存在，也不声称重新检查其本体。
返回包附已验证的旧JSON链，下载一个包就能看到三组raw/EMA配对结果。

已知历史raw FID：baseline20.776653，SRA21.093320；EMA：18.977490、20.059836。
这些只是已验收的旧值，新组结果待服务器执行。比较必须raw对raw、EMA对EMA。
**超过SRA不代表已有生成收益；主要看是否超过同协议baseline。**

## Data、环境及存储

Dataset: Places365. No new data download is performed; the data/cache paths
below refer to existing offline server inputs prepared in earlier experiments.

仅使用服务器已有离线文件，不下载DINO或新模型：

- `pretrained/disploss_checkpoints/sit_b2_disploss.pt`。
- `data/places365_geometry_pilot_spc64/`，含已缩放latent、labels、source_rows、既有rgb及DONE。
- `results/places365_sra_fast_ema_1k_v1/`中的PROTOCOL、SUMMARY、训练和评估JSON。
- 现有官方SRA/fast-EMA代码依赖；上传只新增文件，旧依赖由PROJECT_SOURCES内部核对。
- `data/adm/places365_val256_adm_reference.npz`、`data/adm/classify_image_graph_def.pb`、
  `pretrained/sd-vae-ft-ema/`及原eval YAML。

沿用Python3.10.13/torch2.1.2/numpy1.26.3等mcr2diff环境，requirements仅记录，不要求安装。
本地测试是Python3.12/torch2.5.1 CPU，真实A100 smoke由作业先执行。

新目录 `results/places365_sra_residual_target_1k_v1/`。
保留final（raw/EMA）、一个滚动latest（含Adam/RNG/sampler/统计）、最终A/W及原始统计，
以及两套采样结果；不堆积中间大checkpoint、不自动删除旧文件。
建议预留约15GiB含临时原子写文件；这不是quota检测或精确占用保证。

训练1000步，另有FP64统计及两次10K生成评估；Slurm申请24小时只是上限，
不能用它当作实测耗时。旧对照不额外采样。失败重提同一命令可从滚动断点恢复，
未完成采样按旧策略用新attempt重采，保留失败attempt，不续接未知采样RNG。

## 输出及准确命令

| Output / result | Command | 当前状态 |
|---|---|---|
| 三组raw/EMA FID、sFID、IS比较 | `sbatch scripts/places365_official_sit/slurm_sra_residual_target.sh` | 新组待服务器执行 |
| 只检查环境/输入/旧对照 | `STAGE=precheck sbatch --export=ALL scripts/places365_official_sit/slurm_sra_residual_target.sh` | 不训练 |
| 只跑真实GPU smoke | `STAGE=smoke sbatch --export=ALL scripts/places365_official_sit/slurm_sra_residual_target.sh` | 三步，不是1K/FID |
| 重新收集已完成结果 | `STAGE=collect sbatch --export=ALL scripts/places365_official_sit/slurm_sra_residual_target.sh` | 不训练/不采样 |
| 本地小模型测试 | `python -m unittest discover -s tests -p test_sra_residual_target.py -v` | CPU实现检查 |
| 旧结果复用门禁测试 | `python -m unittest discover -s tests -p test_sra_residual_reference.py -v` | 小JSON链，不加载大权重 |

结束后只下载两个小文件（不需要SHA文件）：

```text
results/places365_sra_residual_target_evidence_时间.tar.gz
results/places365_sra_residual_target_evidence_LATEST.json
```

包内包含新组日志/指标、最终统计矩阵、旧对照JSON和源码，不含大模型与图片。
这是单seed/短预算方向筛选，不承诺显著性，不自动扩展实验或修改论文。
