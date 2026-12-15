# CIFAR-10 scratch20K：保留原实验的诊断恢复入口

本轮仅用于诊断作业284595：baseline 5K完成，SRA记录到200步后子进程exit1，
原Slurm错误文件未记录Python异常。现有证据还不能证明是显存、磁盘配额、
断点保存或算法问题。网络文件系统的全局剩余空间不能替代个人配额。

## 与原实验的关系

不替换原来的183份封存源码，不改配置/损失/学习率/EMA/矩阵/采样参数，
不创建新实验、不删除任何状态。此入口要求已有PROTOCOL.json，并执行原run.py。
训练仍走原来的签名核验与断点恢复：完成的baseline5K经核验后跳过；SRA从其
latest.pt恢复完整状态；若latest.pt缺失则原训练器会从相同初始化重新开始该组。
records到200步不代表有200步完整断点。损坏的latest.pt不自动删除或降级。

新增的只是独立子进程日志：stderr并入该子进程stdout，实时转发至新的Slurm
out，同时保存一份worker_logs。父进程异常也另存并向stdout打印。日志入口
不会调整训练数学、改随机种子或伪造错误原因。stdout管道/日志写盘会改变
墙钟开销，不声称完全相同耗时。

## 上传并恢复5K阶段

把cifar10-sra-scratch20k-recovery-upload-2026-11-02.tar.gz上传项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf cifar10-sra-scratch20k-recovery-upload-2026-11-02.tar.gz

# 只取消这五个已被旧失败依赖挡住的任务，不影响已有结果/其他实验。
scancel 284596 284597 284598 284599 284600

# 仅恢复三组到5K这一阶段，不自动重新提交完整六段任务链。
sbatch scripts/cifar10_sra_scratch20k/slurm_recover_cifar10_sra_scratch20k.sh
```

只提交一次。不在登录节点直接运行GPU恢复入口。本地不连接服务器，不安装依赖，
不需要再次上传CIFAR数据或原代码包，也不需要手动校验SHA文件。

## 查看结果

新作业的stdout文件为slurm-cifar-recover-JOBID.out，stderr为同名前缀.err。
以实际作业号替换JOBID，不要把尖括号占位符直接粘贴到shell。

每次恢复有独立目录：

```text
results/cifar10_sra_scratch20k_v1/worker_logs/本次恢复标识/
```

失败时先发新的Slurm out末尾和本目录中对应子进程的.log文件。
parent_failure.log若存在，也一并下载。不需要下载checkpoint。
原证据collector只收JSON/源码，不会自动包含这些新增.log；必须单独取回日志。
若个人配额导致日志也写不下，脚本会尽力把写盘异常打印到stdout，仍需解决配额，
不会自动清理大文件。

若5K阶段成功，请先确认三组都出现done，再恢复5K评估与后续10K/20K链。
本脚本不修改或自动续接旧afterok依赖，不能把单个5K阶段的成功误认为20K已完成。

## 验证边界

本地用真实标准库子进程验证成功、失败、stderr异常记录和返回码传播，并运行原
CIFAR CPU回归检查；实际A100恢复和原失败原因仍需服务器新日志确认。
这不是另一轮实验或一次参数修复。所有正式FID尚以服务器完成后的证据为准。
