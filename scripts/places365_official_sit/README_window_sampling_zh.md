# C：实际采样时间窗口定位

只用串行机制实验baseline/full最终raw权重。不训练，不修改已有代码或权重。服务器离线，沿用已有VAE、ADM、TensorFlow和mcr2diff环境。

## 提交

上传压缩包到项目根目录，执行：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-window-sampling-upload-2026-10-13.tar.gz
sbatch scripts/places365_official_sit/slurm_window_sampling.sh
```

一个A100 40G任务依次跑四组8张、10步真实GPU/VAE smoke（不算FID），再跑四组正式10K采样和ADM评估。48小时是请求的作业时限，不是实测耗时；若分区只允许24小时可改SBATCH时限，完成组可续跑。预计存储请预留25GiB加余量，个人配额无法由filesystem free判断。

## 固定四组

| 组 | 前75步，t约[0,.3) | 后175步，t约[.3,1] |
|---|---|---|
| baseline | baseline | baseline |
| full | full | full |
| full_high | full | baseline |
| full_rest | baseline | full |

边界0.3在看到本轮FID前固定，是已有t=.1和.5测点之间的中间值，不是已知最佳切换点。不做窗口扫描。一次Heun步的预测与校正均使用该积分区间的模型，前一区间终点校正用左侧模型，下一步开始才切换，避免跨界半步混入另一速度场。

四组均重新采样，不直接拿旧FID充当本轮参照。250步forward Heun，seed42，batch8，标签i%365，CFG1.5且仅前三通道，模型bf16 autocast，VAE fp16且解码batch1。明确读取model权重，不使用EMA。第二模型加载不消耗采样随机流；记录每批初始噪声摘要与标签，汇总时强制四组一致。推理时教师不参与。

## 输入与结果

需要 `results/places365_teacher_mechanism_serial_v1/PROTOCOL.json`，其中train/baseline和train/full的checkpoint_final.pt、metadata.json、TRAIN_DONE.json；既有评估yaml指定的本地VAE；data/adm参考NPZ与Inception图；项目已有依赖源码。不需要DINO权重、教师RGB缓存或另三个模型权重。

主指标FID，次指标sFID/IS。运行后只下载：

`results/places365_window_sampling_v1_RESULTS.tar.gz`

下载包只含协议、指标、回执、环境和代码。不含大NPZ、PNG或权重；生成样本和所有权重均留在服务器，不自动清理。采样器自身会删除本次打包使用的临时npy，并非删除实验权重/正式样本。

完成组会校验并跳过。若采样/评估中断，该未完成组从新attempt重新采样，不沿用部分PNG（旧采样器不能恢复随机状态）；旧attempt保留，可能增加空间占用。每个正式新attempt前要求filesystem至少8GiB空闲，但这不能检测个人quota。不要在同一目录修改代码后硬续跑。

单组summary会同时记录window_arm、两个checkpoint和raw权重标记。旧ckpt字段仅代表baseline加载入口，不表示混合组只用了baseline；应结合新增字段与routing.json解释。

```bash
python -m unittest discover -s tests -p test_window_sampling.py -v
```

本地测试包括真实小型DiT的全程端点与旧采样器逐位一致、相同两模型的混合端点退化一致、窗口边界、只读raw权重及完成回执。服务器真实大模型smoke仍必须执行。服务器环境沿用Python3.10.13/torch2.1.2/torchvision0.16.2/numpy1.26.3，不执行安装或联网。

## 解释边界

这定位教师训练造成的模型变化在哪个采样区间有用，不是证明具体教师内容，也不是确定训练时应该在哪个噪声区间加损失。两种速度场有交互及切换分布偏移，差值不应直接相加解释为因果贡献。单训练seed/单采样seed/10K只作方向性试验，完整CFG采样结果不能由前次有条件MSE直接预测。
