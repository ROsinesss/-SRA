# CIFAR-10 RGB：baseline / SRA / Top-64残差，从随机初始化到20K

日期：2026-11-02。三组单seed，完全随机初始化，不读ImageNet或Places365 checkpoint、不继承旧Adam。只复用CIFAR数据和已核对的原生SRA代码组件，实验参数不来自旧CIFAR脚本。不是SRA原论文ImageNet长程复现。

## 固定设置

| 设置 | 本轮值 |
|---|---|
| 模型 |原生SiT-S规模，12层、hidden384、decoder_hidden_size384、6头、patch2、32×32 RGB、10类|
| 输入 |原始像素uint8→float[-1,1]，无VAE、无latent scaling、无额外augmentation|
| 随机性 |共同seed0初始权重及head；共同sampler/噪声/标签drop随机流；sample seed42|
| 优化器 |fresh AdamW，主干/head LR均1e-4，betas(.9,.999)，eps1e-8，wd0，clip1|
| batch/精度 |global256=micro32×8，FP32、TF32关闭、math-SDPA|
| EMA |独立teacher与evaluation EMA均0.99，每global optimizer更新后各一次|
| 预算 |每组20,000次optimizer更新；不测速、不把smoke算入训练|
| 冷启动 |更新1–1000辅助关闭，1001–2000按0.2×(step−1000)/1000升权，之后0.2|
| 里程碑 |5K、10K、20K，完整恢复Adam/RNG/sampler/EMA及矩阵，不重跑预热|

| 组别 | 辅助项 |
|---|---|
| baseline |纯FM反传，无head梯度或Adam；保留相同诊断forward/RNG消耗|
| SRA |学生h2对齐较低噪声teacher h7，官方cosine沿[B,N,D]的dim1，λ0.2|
| residual_top64 |teacher h10/h2空间中心化→h10减h2岭回归预测→Top64对称软ZCA→学生h2，原384通道Smooth-L1 beta0.05，λ0.2|

层索引h2/h7/h10均为0-based。原生生成时间r=0噪声→r=1图像，训练使用已核验ReferenceClock将sigma=1−r及速度符号转换；teacher_sigma=clamp(student_sigma−0.2U,0,1)，共享clean/noise/实际drop标签。

残差沿用VERSION2，global B×N token统计EMA0.95、ridge0.01×浅层平均方差、epsilon0.05。第1步末及每50步末刷新；当前loss使用上一完成A/W。统计从step1更新，即使辅助权重为0。保留Top64协方差方向，回投原384通道；无PCA64输出头、学生Q、patch权重或token L2。Top64与白化不证明提取了纯语义或删除了纯噪声；与SRA对照同时改变目标与loss，不是target-only。

## Data：服务器已有或没有CIFAR怎么办

规范缓存为`data/cifar10_sra_scratch20k/`，准备后有images.npy、labels.npy、reference_train_50k.npz、DATA.json。训练及FID参考都只用官方**50,000张训练图**，不把10K测试图用于训练。

数据准备自动按顺序检查：

1. `data/cifar-10-python.tar.gz`（本地下载后上传的原包）。
2. `datasets/cifar10/cifar-10-batches-py/`。
3. `datasets/cifar-10-batches-py/`。
4. `data/cifar10_pixels_32/`中的images.npy/labels.npy。
5. `datasets/cifar10/cifar-10-python.tar.gz`。

官方tar和raw batch在读取pickle前验证公开文件身份；不会extract任意tar路径。旧pixel cache必须是50K原始训练图、每类5000、原uint8或可精确还原RGB8的[-1,1]浮点。不接受重复augmentation或任意量化缓存；不覆盖已有不完整目标目录。

服务器prepare/check**没有联网功能**。若缺数据，报MISSING_CIFAR10_DATA并明确上传：

```text
/path/to/mcr2diff_project/data/cifar-10-python.tar.gz
```

该原包大小约163MiB，官方源为`https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`。本地准备入口（不要在离线服务器执行download）：

```powershell
python scripts/prepare_cifar10_sra_scratch20k_data.py download
```

无需手工哈希文件。代码包不包含数据原包，分开上传即可。

另需原来已有的`data/adm/classify_image_graph_def.pb`，以及既有mcr2diff环境。没有DINO、VAE或外部teacher。若graph缺失，程序先停止，不训练后才联网找权重。

## 上传、离线解压、提交一次

将`cifar10-sra-scratch20k-upload-2026-11-02.tar.gz`上传项目根目录；数据若缺失，原包上传上述data目录。然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf cifar10-sra-scratch20k-upload-2026-11-02.tar.gz
bash scripts/cifar10_sra_scratch20k/submit_cifar10_sra_scratch20k.sh
```

submit首先CPU离线准备/核数据、graph和源码，缺输入时不会提交GPU任务。都齐后自动提交六个afterok依赖作业：

```text
三组各到5K → 5K三套EMA评估 → 三组各续到10K → 10K三套EMA评估
→ 三组各续到20K → 20K六套raw/EMA评估
```

一条命令提交全部，每个作业内串行处理三组，最多一张A10040G。每阶段24h是调度上限，不是实际耗时估计。未安排吞吐测速。正式训练前只有三组各两步运行检查、独立辅助梯度探针与两张图Inception检查；全部对象丢弃后重新初始化正式训练，未消耗任何生产步数。

## 采样与指标

| 训练步 | 权重 | 每组样本数 | 三组合计评估套数 |
|---|---|---:|---:|
| 5K |EMA |10K|3|
| 10K |EMA |10K|3|
| 20K |raw＋EMA |各10K|6|

共12套采样，sample seed42，Heun250，CFG1.5作用于全部3个RGB通道，标签i%10；模型输出直接clamp/round至uint8，无VAE。所有组相同协议，不能直接与Places365的FID数字比较。

Torch采样与TF指标在不同子进程，不同时占满GPU。ADM FID/sFID/IS数学沿用原实现，但**明确从实际CIFAR训练50K提取参考特征**，缓存mu/sigma/mu_s/sigma_s，并绑定graph/reference/代码身份；绝不把生成样本自身特征当作参考，不使用Places统计。第一次拟合后后续复用参考统计，变化则拒绝静默复用。

训练和采样进程完全隔离，评估不会消耗下一段训练RNG。明确选择raw/EMA，无自动fallback。主要看20K同预算raw FID；EMA的5K/10K/20K曲线和sFID/IS都保留。不因中间某个最优数值提前挑checkpoint宣称方法有效。

## 结果、恢复与保留

所有输出放新目录`results/cifar10_sra_scratch20k_v1/`，不使用旧CIFAR/Places输出。

| 结果/操作 | 精确命令或位置 |
|---|---|
| 一键三组训练与全部评估 |上面的submit脚本|
| 只核验已有数据 |`python scripts/prepare_cifar10_sra_scratch20k_data.py check`|
| 训练恢复到指定里程碑 |`sbatch --export=ALL,PHASE=train,STEP=10000 scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh`|
| 指定里程碑评估恢复 |`sbatch --export=ALL,PHASE=eval,STEP=10000 scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh`|
| 只收集 |`sbatch --export=ALL,PHASE=collect scripts/cifar10_sra_scratch20k/slurm_cifar10_sra_scratch20k.sh`|
| CPU真实tiny/workflow测试 |`python -m unittest discover -s tests -p 'test_cifar10_sra_scratch20k_*.py' -v`|
| checkpoint |`<condition>/train/checkpoint_0005000.pt`、`checkpoint_0010000.pt`、`checkpoint_0020000.pt`|
| 完整恢复状态 |`<condition>/train/latest.pt`，含Adam/RNG/sampler/双EMA/矩阵|
| 对照与曲线 |SUMMARY.json，含全部已完成指标与同step baseline差值|

若某个阶段失败，后续afterok任务不会自动跟随新恢复任务。先检查squeue/sacct，确认原任务结束，再单独恢复失败阶段和依赖下游，不盲目重交整条链。STEP可取5000/10000/20000，默认run key不变。

建议预留至少20GiB额外服务器空间，所有milestone权重、latest、矩阵、samples和参考统计保留，不自动清理。代码包包含166份原有不可变组件与本轮新代码，不依赖任何旧实验结果/权重；旧组件若存在必须字节一致。

每个阶段都会收集小证据，最终只下载：

```text
results/cifar10_sra_scratch20k_evidence_时间戳.tar.gz
results/cifar10_sra_scratch20k_evidence_LATEST.json
```

LATEST最终必须COMPLETE，意味着三组9个训练里程碑和12套评估完整。中途INCOMPLETE不是错误也不是最终完成。大权重不包含在证据tar中，留服务器供后续分析。

## Environment与验证边界

服务器使用既有Python3.10.13、torch2.1.2、torchvision0.16.2、timm1.0.27、numpy1.26.3、TensorFlow2.12、SciPy1.11.4、CUDA12.1、glibc2.17和A10040G。requirements只记录已安装环境，不执行升级安装；实际每阶段环境写ENV JSON。

本地CPU检查不等于A100正式训练/FID已跑通；实际长任务由用户在离线服务器执行，回传后再验收。跨硬件/库不保证逐位一致。没有测速、没有多seed、没有修改论文，也不生成任何虚构训练或指标结果。
