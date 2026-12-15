# 单 seed 主干—投影机制 pilot

目的：比较辅助任务变容易、原始主干更容易读出教师信息、生成质量改善这三件事是否同时发生。本轮不是新方法验证，也不是正式 REPA 复现。

## 上传和运行

这是现有离线 geometry pilot 工程的增量包，不含数据、环境或权重。上传 `places365-mechanism-pilot-upload-2026-10-08.tar.gz` 到服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-mechanism-pilot-upload-2026-10-08.tar.gz
sbatch scripts/places365_official_sit/slurm_mechanism_pilot.sh
```

一张卡依次执行六组，不需要提交六次。记录实际 JOBID，使用 `tail -n 80 slurm-实际编号.out` 和对应 `.err` 查看日志。不要照抄“实际编号”。

可选先做不训练的检查：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/run_mechanism_pilot.py --stage precheck
```

提交脚本使用现有 mcr2diff 环境，不下载、不安装依赖、不要求用户执行哈希命令。程序内部仍校验缓存和完成证据，以防错误续跑或错误清理。

默认申请 144 小时，不代表已经测得 144 小时内完成。若分区不允许此上限，按管理员允许的时长调整 `#SBATCH --time`，到时重新提交同一个脚本即可从最近保存点继续。训练每 100 步覆盖一个恢复点；评估中断可能需要重新采样当前组。先看 baseline 前 100 步耗时，再判断一周预算，不能仅依据小模型测试承诺完整耗时。

## 必须已有的资源

- `data/places365_geometry_pilot_spc64`：之前生成的配对 RGB/latent 缓存。
- `pretrained/disploss_checkpoints/sit_b2_disploss.pt`：统一起点，不使用旧 Places365 baseline 充当本轮 baseline。
- `pretrained/dinov2` 和 `pretrained/dinov2_vitb14_pretrain.pth`：现有本地教师代码和权重。
- `data/adm/places365_val256_adm_reference.npz`、`classify_image_graph_def.pb`。
- 既有 eval YAML 指向的本地 VAE，以及先前 pilot 的训练、采样、ADM 评估代码。

任一缺失时停止，不尝试联网获取。

## 六组固定设置

| 组 | 可训练部分 | 辅助项 |
|---|---|---|
| baseline | 主干 | 无 |
| repa | 主干 + 三层 MLP | DINOv2 token cosine 对齐，λ=0.5 |
| repa_linear | 主干 + 线性投影 | 同一教师和目标，λ=0.5 |
| head_only | 只有三层 MLP | 主干固定在统一初始权重，λ=0.5 |
| mcrr | 主干 | 既有 EMA 全局编码率实现，λ=0.01 |
| disperse | 主干 | 既有 pairwise dispersion 实现，λ=0.25 |

所有训练 seed=0、1000 optimizer steps、microbatch=8、累积32、学习率2e-5、FP32/TF32。这些 λ 沿用试验约定，不意味着梯度强度相同。挂接位置沿用项目索引 `blocks[2]`，不要与从1开始计数混淆。MCRR 与 Disperse 的批内统计使用 microbatch=8，而非累积后的256张。

原图每类64张中，56张训练、8张留出。原图及翻转图始终同集合。该划分与旧 pilot 不同，只在本轮六组内部比较。每组起点、训练数据顺序、噪声随机流匹配；不保证跨设备逐位一致。

## 保存什么、如何解释

训练第0/500/1000步记录同一留出小面板的 FM/辅助损失、几何和共享前缀梯度关系，噪声时刻 t=0.1/0.5/0.9（0是噪声、1是图像）。MCRR 测量恢复 EMA 状态，不改变后续训练。

最终用统一新 ridge 读出器从原始条件 token 预测教师 token。每类1张训练原图拟合、另一张留出原图测试，固定16个空间位置。不使用留出目标选择超参数。这衡量条件特征中教师信息的线性可读性，不是分类准确率，也不证明后续生成计算利用了它。

五个主干训练组各采10K图，记录 FID（主要）、sFID、IS。Heun250、CFG1.5、采样seed42，使用raw model而非EMA。head_only 主干没有变化，故不花时间采样它；不能把它当成训练后的 baseline FID。

几何 effective rank 是每8样本batch的统计，上限8，不是全数据有效秩。梯度余弦是局部原始梯度关系，不是Adam实际更新或长期因果证明。单seed、10K FID只筛选方向，不能依据很小差值下定论。投影容量变化也会改变优化条件，本轮不能单独证明“投影吸收了全部收益”。

## 存储与恢复

本轮目录 `results/places365_mechanism_pilot_v1`。每组完成训练、探针及必要评估后，先打包并逐文件验证小证据，再删除**该组本次生成**的 latest/final checkpoint 和采样 PNG/NPZ。保留日志、诊断、指标、协议、环境记录及证据包，不触碰旧实验、缓存或预训练权重。清理前写恢复记录，中断后可重新提交。

需要留足当前一组的优化器恢复文件、最终权重和10K采样临时空间，建议至少30GiB空闲（不是精确峰值承诺）。清理后不能直接继续训练该组或重新计算新诊断，必须重新训练；这是本轮“只留结果”的存储取舍。

最终只下载：

```text
results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz
```

程序遇到错误会停止并保留当前未完成文件。源码、数据或协议改变会拒绝续跑，避免混合不同实验。

开发用 `--stage smoke` 是六组各2步、仍含完整诊断/探针、不算FID的单独目录；它保留调试权重，普通用户无需额外运行此模式。

## 已验证和未验证

本地测试命令：`python -m unittest tests.test_mechanism_pilot -v`。真实小型DiT CPU/CUDA六目标、冻结主干、EMA/RNG恢复、配对切分、探针和安全清理测试通过。已由独立subagent审查并修复两项问题。服务器A100上的完整教师/主干/ADM链路、峰值显存和总耗时未实测；第一次正式运行仍需观察日志。
