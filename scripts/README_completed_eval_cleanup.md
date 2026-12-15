# 已完成短程评估产物与 smoke 权重：定向清理

日期：2026-11-02。适用于本项目的离线服务器，只做用户已同意范围内的清理，
不运行新实验、不修改任何论文或封存的实验源码。不是泛化的全盘清理器。

## 为什么需要清理

用户回传GPFS配额：用量1439626256KiB、软限额1073741824KiB、硬限额1439645696KiB，
距硬限额约19MiB；CIFAR完整latest约628MiB，写临时断点时失败。显示宽限剩余约18小时。
软限额仍超约349GiB，只释放一个断点的空间不能解决宽限期到期问题。
这些是回传时的状态，不代表运行本脚本时仍剩同样时长或容量。

## 可以删除什么

1. 有可核验完成记录、有效指标且原始训练checkpoint仍存在的Places365短程评估产物：
   最多10K张生成图像的samples*.npz，以及评估专用sampling_model.pt/sampling_ema.pt副本。
2. 限定的独立smoke运行中，有smoke协议与完成证明的测试权重。

不凭扩展名或目录后缀就批量删。未知格式、缺少完成记录/指标/源权重、路径不安全、
软链接、状态变化等情况都跳过或停止，并保留理由。不能因此保证释放足够349GiB。

## 必须保留什么

- 当前整个results/cifar10_sra_scratch20k_v1及其派生同名前缀运行。
- 正式非smoke训练的所有原始checkpoint、latest及优化器/RNG/矩阵状态。
- 原AAAI实验的50K生成样本和results/places365_main_*核心权重。
- results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt共同起点。
- 所有训练数据、缓存、预训练模型、参考样本和全部JSON/CSV/日志/源码。

本清理器不进入data目录、不做递归目录删除，也不自动清除PNG小文件树或不明确的失败产物。

## 上传与执行

上传completed-eval-storage-cleanup-upload-2026-11-02.tar.gz到项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf completed-eval-storage-cleanup-upload-2026-11-02.tar.gz
bash scripts/run_completed_eval_cleanup.sh
```

先生成并显示本次计划，检查汇总后，在终端输入：

```text
CLEAN_COMPLETED_EVAL_ARTIFACTS
```

才会开始删除。输入其他内容或Ctrl+C则不会执行删除。
脚本使用已有mcr2diff环境，仅标准库，不联网、不安装、不使用GPU、不排训练队列。
删除前要求Slurm可查询且没有其他活动作业，并检查实验锁；不要同时提交新任务或手工改相关目录。

这里只检查元数据和完成记录，不再du整个HOME，也不扫描几百万图片。原始大权重不会被载入
或逐文件全量重新哈希；使用保留文件的路径/身份/大小/时间及小JSON绑定核验。
不需要手动SHA文件，也不生成无法下载的大备份包。

## 可分步运行

只预览：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python \
  scripts/cleanup_completed_eval_storage.py plan \
  --root /path/to/mcr2diff_project
```

apply/verify使用plan输出的确切plan.json路径；交互入口已自动处理，无需手填时间戳。
计划和小报告保存于storage_cleanup_reports/targeted_eval_本次标识/，LATEST仅指向最近计划。
终端会输出确切路径。配额几乎满时，如果连小计划也无法写入，脚本停止，不先删后补记录。

## 删除后的含义

这是永久删除已同意的可重建产物，不是移到垃圾箱。保留源训练权重不等于已经备份了生成图像；
以后重新评估需要重新导出采样权重/重新采样，仍要相应计算时间。
旧DONE.json中的文件路径保留原样，原严格collector可能因样本/副本已清理而拒绝重复核验。
本工具不伪造DONE、不重写旧指标、不把缺失文件假装成仍存在；清理报告明确记录有意删除。

删除前逐项复核全部计划，再按精确文件路径删除；删除日志和保留文件核验结果另存。
任何步骤中断或失败都应先查看报告，不重复盲目执行apply。

结束后请回传终端汇总、report.json（若已生成）和GPFS配额输出。
GPFS复制/计费、硬链接及后台释放等可能使文件逻辑字节与实际配额变化不同，最终以mmlsquota为准。
成功清理不等于已经低于软限额，更不会自动恢复CIFAR训练。
