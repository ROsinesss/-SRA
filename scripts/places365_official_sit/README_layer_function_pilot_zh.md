# 后层教师指导 + 早层功能测试（单 GPU，离线）

这是内部小型方向实验，不是论文修改。新增三个匹配训练组，同时在现有 baseline/MLP/linear 三个保留模型上做推理干预。不新增梯度修正规则，不改旧权重、不清理任何已有结果。

## 上传、解压、提交

将 `places365-layer-function-upload-2026-10-10.tar.gz` 上传至项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-layer-function-upload-2026-10-10.tar.gz
sbatch scripts/places365_official_sit/slurm_layer_function_pilot.sh
```

默认依次运行：输入检查 → 旧三模型功能测试 → 新三组训练 → 新模型同类内容读出 → 新三模型10K评估 → 打包。

已有服务器mcr2diff环境、配对缓存、DINOv2、VAE、ADM参考、初始ImageNet模型都沿用，不联网、不安装。要求前两轮服务器目录仍在：`results/places365_core_weights_v1`、`results/places365_core_observation_v1/PROTOCOL.json`、`results/places365_core_content_v1` 的eval/DONE与指标。初始权重仍为 `pretrained/disploss_checkpoints/sit_b2_disploss.pt`，不是从上一轮微调终点继续训练。

单张A100 40G，申请8CPU、40G主存、24h。完整时间未实测，训练量为3×1000优化步（每步32×8图），另加3×10K采样；可能需超时续跑，不能保证一次24h内完成。建议新增可用个人配额至少约40GiB，最好50GiB余量，实际依模型与PNG大小变化。保留新final、projector、latest及采样文件，不保存每100步的独立历史checkpoint。

## 训练对照

| 组 | 零基block编号 | 每层辅助系数 | 投影头 |
|---|---|---|---|
| early |2|0.5|独立MLP |
| late |8|0.5|独立MLP |
| dual |2和8|各0.25|两个独立MLP |

三组都重新训练：同主干初始参数、seed0、训练原图划分、采样顺序、噪声/时间/CFG-dropout随机流、1000步、AdamW lr2e-5、weight_decay0、float32/TF32。每个MLP使用同一固定seed12345独立初始化，不共享可训练参数，且不改变训练随机流。

本轮early是新的公平对照，不把它视作旧MLP的字节复刻（投影初始化种子改变）。先看新的early是否保留预期FID表现，再比较late/dual；旧baseline及旧两组的已验证评估会作为参考附入包。dual多一个头，有额外训练参数/计算；总系数相等不代表梯度/算力相等。

第0/500/1000步记录同一8图留出面板上的FM、每层辅助值、合并及每层梯度范数/夹角。所有组的梯度诊断统一在embedding与block0–8（不含final_layer）上，禁止据此自动调整梯度。中途有保存、可恢复optimizer/sampler/RNG。最终原始model用于采样，不用EMA。

每组最终还测t=0.1/0.5/0.9，条件与null分支，block2/8/11的同类教师残差读出，沿用上一轮16fit/4test每类与固定ridge。生成评估沿用10K、sample seed42、Heun250、CFG1.5、cfg_channels3、cycle标签、batch8，给出FID/sFID/IS。

## 功能测试：在现有三模型上，不更新参数

只干预block2输出，t=0/0.1/0.5/0.9，条件与null分支各测，合计24个cell。

1. 使用每类16张训练原图的16个固定token拟合类别/位置中心化的教师残差ridge读出。由其转回raw hidden坐标的斜率矩阵取前16个左奇异方向；这是“该线性读出敏感的方向”，不是唯一语义子空间或保证最有用的信息方向。
2. 训练图估计完整256位置的类均值。测试选每类第1张留出原图，共365图，与拟合集不交叉，测试教师内容不用于选方向/剂量。
3. 在原模型内部，把“隐藏特征减去训练类别/位置均值”沿这些方向的投影削弱5%/10%。这不是把全部特征削弱5%/10%，实际总扰动不超过对应比例的类中心化残差范数。
4. 三个固定随机16维方向组作为对照，每张图匹配目标干预的总扰动L2范数。记录缩放倍数与相对残差/原特征范数。各token的局部分布/协方差不保证匹配；随机投影的局部削弱比例可能大于目标5%/10%，所以只主张整图范数匹配。
5. 零扰动sham必须还原输出。记录干预前后逐图速度MSE、速度输出变化MSE，以及**冻结读出器**的教师残差预测MSE。检验削弱方向是否真的损害教师内容可读性，不能预设它必然如此。

所有模型参数冻结，hook结束移除，不跨模型替换坐标。条件/null分支都借助真实类别选择训练均值，是离线监督诊断，不是可部署生成算法。目标比随机更敏感只能支持当前方向具有功能相关性，不能单独证明FID改善机制；扰动可能离开训练分布，仍需谨慎解释。纯噪声、剂量、随机组和sham是必要对照，不是完整因果识别。

## 结果与恢复

全部完成下载一个包：

```text
results/places365_layer_function_v1_RESULTS.tar.gz
```

如果后续训练未完成，功能测试先单独生成：

```text
results/places365_layer_function_v1_FUNCTION.tar.gz
```

包不含大模型或生成图片，但服务器保留这些文件。新权重位于 `results/places365_layer_function_v1/train/{early,late,dual}/`。训练每100步覆盖latest并保存optimizer/sampler/RNG，重跑从最近保存步继续；完整训练/读出/评估会校验后跳过。未完成采样从新attempt重启，旧attempt不删除，可能增加空间。

超时后重新提交同一个sbatch命令。不应在运行中修改任何代码、旧数据或权重，也不要同时运行此流程或直接调用其内部子脚本。

可选排查（同一入口，按需使用，不必全部执行）：

```bash
sbatch --export=ALL,STAGE=precheck scripts/places365_official_sit/slurm_layer_function_pilot.sh
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_layer_function_pilot.sh
```

smoke为三个真实模型各2步、accum1，独立输出 `_smoke` 目录，不做FID，也保留smoke权重，会额外占空间。正式作业直接提交默认命令即可。

## 本地检查范围

`python -m unittest tests.test_layer_function_pilot -v`：实际小型DiT训练前后向、功能干预CPU/CUDA、范数匹配/sham、独立投影头、原坐标转换、完成记录、诊断RNG和小型optimizer/sampler/RNG恢复。完整A100训练、采样、Slurm以及服务器中断恢复尚未实测。无GPU逐位确定性保证。独立subagent已审查并指出的参数范围问题已修复。
