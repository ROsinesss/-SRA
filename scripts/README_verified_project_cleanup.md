# 已核验候选的一次性清理

日期：2026-11-02。本包对应用户批准的三类候选，不是全项目自动清空工具。
仅用现有 Python3.10 标准库，服务器无需联网、安装软件或激活环境，不申请 GPU。
调度资源：CPU2核、4G内存、12小时上限；上限不是耗时预测。

## 上传与执行

把 `verified-project-cleanup-upload-2026-11-02.tar.gz` 上传到项目根目录，运行：

```bash
cd /path/to/mcr2diff_project
tar -xzf verified-project-cleanup-upload-2026-11-02.tar.gz
sbatch scripts/slurm_cleanup_verified_project_candidates.sh
```

只提交一次。脚本按“核验→列出计划→全量再次验证→删除通过项→检查保留项与配额→打包报告”串行执行。
此脚本内的确认令牌对应已经批准的候选范围；不能用于扩大删除范围。
若想只预览，将提交命令改为：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/cleanup_project_candidates.py plan
```

## 这次会检查哪些文件

1. 上次正式退役的77批10K评估对应的PNG。必须有相符的旧清理完成证据，源模型、指标和签名元数据保持原样。
   逐目录要求000000.png至009999.png，不能混有其他文件/子目录；逐图读取PNG头核验256×256 RGB。
2. 明确测试用途的smoke权重。必须核验2/4/2000步等对应协议、训练记录和保留的正式对照。
   旧无签名schema单独检查，不假装具有现代TRAIN_DONE。保留统计矩阵、anchor、targets和whitening小文件。
3. 旧训练曲线的10K NPZ。要求原模型仍在，逐点指标、summary、results、曲线表和原始数据头相互对应。

曲线35份候选中，8份MCRR0.03和1份rho0.05因原路径模型已不在，预期会保留，不用final冒充缺失的中间checkpoint。
ImageNet官方80的smoke没有找到同设置正式替代组，本次不纳入。
其他候选只在服务器当前证据全部满足时清理，不能承诺按候选容量上限释放空间。

## 明确保留

- 所有非候选正式模型、原论文核心50K样本、共享Places36550K起点、当前整个CIFAR运行。
- 原始数据、latent缓存、预训练模型、VAE、教师、评估参考与Inception图。
- 全部JSON/曲线表/配置/日志/代码/诊断证据和小型变换矩阵。
- 缺少原始模型或有其他用途/引用不明确的采样产物。

这不是备份。PNG或曲线NPZ删除后，该次精确图像不再保留，再采样需要计算，也不保证逐字节相同。
旧收集器可能仍要求这些被主动退役的产物；本程序保留原始结果，不伪造其可用性或改写成功回执。

## 防误删与现场约束

- 候选来自已回传的完整审计和已验收的清理报告，不按任意通配符删除。
- 原有结果JSON集合/身份改变，或出现无法解释的新元数据，会拒绝计划，需先检查变化。
  已知图像专用目录不用于搜索新元数据；其中待删PNG目录会逐一核对完整文件集合。
- 仅通过的类别进入计划；证据不足的组保留并写明原因。计划生成时若图像头/完整文件集合异常则整次停止，不边删边猜。
- 应用前重新发现资格、核对全部目标和保留文件，全部通过后才执行第一项删除。
- 拒绝符号链接、目录跳转及多硬链接目标；没有递归删除，仅对明确文件逐一unlink。
- 检查Slurm空闲并持有Linux锁。请勿同时运行手工训练、采样、整理或上传覆盖已有实验文件。
- 770000个PNG的现场检查/删除会有大量GPFS元数据访问，可能较慢；日志约10秒更新进度，不需要反复提交。
- 旧审计跨节点比较不将st_dev当作持久标识；本次同节点计划/应用仍严格比较device、inode、大小和修改时间。
- 删除意向先持久化，失败时报告真实已删计数，不声称自动回滚。中断或失败后先回传报告，不盲目重复apply。

## 看日志和下载

```bash
tail -n 50 "$(ls -t slurm-verified-clean-*.out | head -n 1)"
tail -n 80 "$(ls -t slurm-verified-clean-*.err | head -n 1)"
```

结束时下载 `[download]` 打印的唯一报告包：

```text
storage_cleanup_reports/verified_candidates_具体标识.tar.gz
```

里面只有计划、压缩文件清单、删除日志和验收报告，没有庞大原始文件，不需要手动SHA校验。
放回本地results后再验收；不要把 `CLEANUP_VERIFIED` 等同于配额已经恢复。
report.json记录清理前后真实GPFS查询；低于软限制且有训练余量后再恢复CIFAR，本程序绝不自动提交训练。

## 本地测试

无服务器数据依赖。测试只创建并清理工作区内独立合成临时目录，不操作用户科研文件：

```bash
python -m unittest discover -s tests -p "test_project_cleanup*.py" -v
python -m unittest discover -s tests -p "test_cleanup_project_candidates.py" -v
```

标准库无额外依赖，随机种子不适用：工具不执行随机训练或采样。GPU、真实Slurm/GPFS和Linux现场锁需以服务器运行结果为准。
上传包的全部文件均为新增路径，不覆盖既有183个封存实验源文件，也不修改此前清理工具。
