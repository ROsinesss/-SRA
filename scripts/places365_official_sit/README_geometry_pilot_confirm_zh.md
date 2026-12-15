# Baseline / REPA 两个追加 seed：仅保留结果

本包是现有成功运行的离线 pilot 的增量代码包，不含数据或教师权重，不安装或下载依赖。不是匿名投稿附件。

## 运行

上传 `places365-geometry-confirm-2026-10-07.tar.gz` 至服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-geometry-confirm-2026-10-07.tar.gz
bash -n scripts/places365_official_sit/slurm_geometry_pilot_confirm.sh
sbatch scripts/places365_official_sit/slurm_geometry_pilot_confirm.sh
```

一个任务、一张 A100，依次运行 seed1 baseline、seed1 REPA、seed2 baseline、seed2 REPA。每组1000步，batch=8×32、layer2、REPA系数0.5、raw model、10K采样、采样seed42，其余沿用已完成pilot。配对子集不变，不重新抽样。不运行relation。唯一的非seed训练参数变化是checkpoint保存间隔从250改为1000，不改变优化步骤。GPU未强制确定性算法，不承诺逐位一致。

复用 `data/places365_geometry_pilot_spc64`、本地DINOv2、初始化权重、VAE和ADM参考文件。使用现有mcr2diff环境（Python3.10.13、Torch2.1.2、torchvision0.16.2）；不要升级环境。原seed0不重跑、不清理。

## 存储策略

每组不保存中间checkpoint。最终checkpoint和采样临时权重只暂存，完成评估、收集证据并核对包内文件与原文件一致后，删除该新实验目录下的最终checkpoint以及eval中的`.pt`、`.npz`、`.png`。下一组随后开始。留下训练日志、元数据、评估协议、指标、完成标记和轻量证据包。

这会牺牲后续追加模型分析、图片目视检查和重新计算指标的能力。如需要这些能力，应在运行前改为保留模式；当前脚本按本次要求固定只留结果。运行期间仍需要临时磁盘空间，不是零磁盘占用。任何评估/证据核验失败都会停止，清理前失败的该组大文件保留。

完成后只下载：

`results/places365_geometry_confirm_v1_ALL_RESULTS.tar.gz`

其中有四组小证据包和汇总JSON。与已下载的seed0包一起判断三seed一致性。无需手工哈希核验。

## 中断处理

已评估并清理成功的组有`RESULTS_ONLY.json`，重新提交本脚本会核验并跳过，不因checkpoint缺失重训。请不要对这些已清理组单独使用旧runner的train/eval/collect入口。

训练中断且尚未产生最终checkpoint时，因为没有中间checkpoint，不能断点续训；重提时会保留旧训练目录为`interrupted_training_时间戳`，然后从初始化重跑同一个seed，不混合训练日志。采样/评估失败但最终checkpoint仍在时可重新提交，采样用新attempt。

使用Linux文件锁防止重叠运行，进程退出或被终止后内核自动释放。锁文件保留是正常的，不要删除它。不要同时提交两份。错误时保留所有日志，不要自行递归删除目录。

耗时以之前的pilot为参考，四组可能约8–10小时，不含排队且非保证；脚本申请36小时。训练只占小部分，10K采样和评估是主要开销。
