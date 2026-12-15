# 两个50K→51K小实验：残差cosine目标与更强原SRA配方

日期：2026-10-30。新增两组，各单seed、1000步，不改旧实验或论文。

| 条件 | 教师目标 | cosine最大λ | 主干LR | fresh投影头LR |
|---|---|---:|---:|---:|
| combo（已有对照） |原始在线教师h7 |0.2|2e-5|1e-4|
| residual_top64（新） |中心化h10减h2岭回归预测，再Top-64软白化 |0.2|2e-5|1e-4|
| strong_cosine（新） |原始在线教师h7 |0.3|2e-5|2e-4|

两组都重新加载同一个成熟Places365 **50K raw baseline及其主干Adam历史**，各自新增1000步至51K；不继续任何已有51K辅助组。保留已训练365类与null嵌入，fresh head初始化相同。教师EMA与生成评估EMA是独立状态，均为0.99，各在完整optimizer.step后更新一次。

residual_top64相对combo比较的是整个教师目标处理管线，包括目标层、去空间均值、减浅层线性预测与谱处理，不是单独白化的因果拆解。strong_cosine同时改变λ和head LR，是整体配方筛选，不能把差异单独归因于其中一项。没有预设新组有收益。

## 固定训练协议

seed0；所有组从相同新fork RNG/数据流起跑。全量原图/hflip latent cache；global256=micro8×32；FP32、TF32关闭、math-SDPA、clip1、weight decay0。主干LR与成熟Adam moment/counter继承不变，只给新投影头设置单独LR。

学生h2，官方head 768→1536→768；cosine严格保留官方默认dim=1，在[B,N,D]上沿空间patch轴比较，再对[B,D]取均值。不是每token跨通道cosine，没有换成PCA64维投影头，也不额外给学生乘Top64范围投影Q。

λ从局部第1步的0线性升至第200步最大值，随后固定。第1步用FM-only backward，head.grad=None，不产生head Adam状态。教师输入仍为官方`sigma_teacher=clamp(sigma_student−0.2U,0,1)`，共享干净latent、同一高斯噪声与实际类别drop。没有额外时间门控、Patch权重、token L2归一化或对齐权重余弦衰减。

## 残差Top-64目标

用同一次低噪声教师前向，hook得到h2与h10。每张图分别去空间均值，得到Cs、Cd；在完整global batch的所有B×N token上累计Σss、Σsd、Σdd，每个完整更新结束后以0.95动量更新一次。岭系数为`0.01*trace(Σss)/768`，求解A后，残差为`R=Cd−CsA`。

沿用既有VERSION2 OnlineResidual：第1个完整更新末以及每50步末刷新A/W，当前loss只使用前一个已完成更新的变换。根据残差协方差的最大64个特征值，构造对称768×768软ZCA；增益为`(lambda_i+0.05)^−1/2`，尾部增益为0。目标仍为768通道、秩至多64。它不保证严格单位方差，也不保证留下的是纯语义或无噪声信息。

第1步只收集矩阵且不回传辅助损失。之后不得在非零λ时使用未就绪的矩阵。latest完整保存Σss/sd/dd、A/W、刷新计数、model、teacher、独立evaluation EMA、Adam、sampler及所有RNG；恢复时同步验证。最终另保存statistics.pt，不重新离线拟合或清空在线状态。

## Data / 既有离线输入

The dataset is the existing prepared Places365 training cache at `data/places365_train_latents_official_hflip`. No network download or installation is performed.

服务器须保留：

- `results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt`及原metadata。
- 完整full cache，3,606,920条latent/label行，不是旧small subset。
- `results/places365_sra_warm50k_1k_v2`、`places365_sra_cosine_teacher_1k_v1`、`places365_sra_cosine_ablation_1k_v1`与`places365_sra_cosine_combo_1k_v1`中既有JSON、权重与样本。
- 相同VAE、ADM reference、Inception graph，以及130个既有代码依赖。

baseline、原cosine、A、B和combo通过原协议、实际指标JSON与完成合同验证后只读复用，不重新训练，不手抄数字。程序会检查输入/旧代码身份；缺失或改变时停止，不降级换配置。用户无需手工SHA校验，不生成单独SHA文件。

## 上传与一次提交

上传`sra-cosine-targets-1k-upload-2026-10-30.tar.gz`到项目根目录后执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf sra-cosine-targets-1k-upload-2026-10-30.tar.gz
bash scripts/places365_official_sit/submit_sra_cosine_targets_1k.sh
```

只提交一次：一个训练作业串行跑两个新组，afterok自动接四次串行raw/EMA评估，最多一张A10040G。新namespace必须实际通过真实源转换/下一步Adam门禁、每组两步完整模型GPU smoke和VAE decode后才训练，不能复制旧PASS。smoke结束后生产重新初始化源权重与RNG，不把smoke更新算进1000步。

| 操作 | 命令 |
|---|---|
| 两组训练＋自动依赖评估 |上面的submit脚本 |
| 中断训练恢复，先确认原作业结束 |`sbatch --export=ALL,PHASE=train scripts/places365_official_sit/slurm_sra_cosine_targets_1k.sh` |
| 只恢复评估 |`sbatch --export=ALL,PHASE=eval scripts/places365_official_sit/slurm_sra_cosine_targets_1k.sh` |
| 仅收集结果 |`sbatch --export=ALL,PHASE=collect scripts/places365_official_sit/slurm_sra_cosine_targets_1k.sh` |
| 本地CPU测试 |`python -m unittest discover -s tests -p 'test_sra_cosine_targets_*.py' -v` |

如果训练失败，原afterok评估不会自动改为跟随新恢复作业。恢复训练完成后另交“只恢复评估”。不要重复提交整套流程。两个作业各24h是调度上限，不是预计耗时。

## 结果与下载

raw与独立EMA都测FID/sFID/IS，各10K样本、seed42、Heun250、CFG1.5、相同reference/评估网络。raw FID为主要比较，EMA及其他指标配对保留，不根据哪项更好临时改变主要指标。

| 输出 | 内容 | 生成命令 |
|---|---|---|
| `<condition>/train/sra` |full latest、final、metadata、每10步日志与DONE，残差组另有statistics.pt |上述train阶段 |
| `<condition>/eval/sra/model`及`ema` |四套采样、原始ADM指标、DONE |自动eval阶段 |
| `SUMMARY.json` |每个新组对baseline/原cosine/A/B/combo的差值 |各阶段自动collect |

完成后只下载：

```text
results/places365_sra_cosine_targets_1k_evidence_时间戳.tar.gz
results/places365_sra_cosine_targets_1k_evidence_LATEST.json
```

LATEST须为COMPLETE，而不是TRAINING_COMPLETE。包中只有小证据和代码，不含大权重/NPZ。全部旧数据、新rolling/final权重、在线矩阵及样本留在服务器，不自动清理。建议至少30GiB额外空间，采样重试可能需要更多。

## Environment / 解释边界

沿用服务器Python3.10.13、torch2.1.2、CUDA12.1、Linux glibc2.17、单A10040G。requirements仅记录已有离线环境，不要求pip安装升级。入口记录实际环境与源码身份。

本地Windows tiny CPU测试不代替A100门禁、实际训练或FID；本地不能执行Bash/Slurm时如实标注。新实验是私人单seed1000步筛选，不是原论文完整复现，不由小幅单次差值推断稳定性或显著性。本轮不修改论文，也不扩大训练规模。
