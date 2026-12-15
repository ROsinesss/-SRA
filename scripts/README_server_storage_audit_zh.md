# 服务器项目存储盘点：只读版

用途：先盘点，确定备份范围；备份到本地并验收之后，再另写清理脚本；清理后重新盘点作对照。

本脚本不会删除/移动实验文件，不会加载 checkpoint，不会计算文件哈希，不会解压任何实验包。只把报告写到项目根目录下 `storage_audits/时间戳/`，然后打包成一个小报告包。

## 上传和运行

上传 `server-storage-audit-2026-09-28.tar.gz` 到服务器项目根目录。无需哈希检查。

```bash
cd /path/to/mcr2diff_project
tar -xzf server-storage-audit-2026-09-28.tar.gz
python scripts/audit_server_storage.py --root /path/to/mcr2diff_project
```

Python 3.8或更高即可，无需激活深度学习环境、安装包或申请GPU。这是文件系统扫描；登录节点如有限制，请在普通CPU作业节点执行。文件很多时可能需要几分钟或更久，每5万文件打印进度，不是卡住。

上传包只包含这个新增盘点脚本与说明文件，不会覆盖训练器、数据和旧结果。

## 下载结果

结束时打印：

```text
[download] only this report archive: /path/to/mcr2diff_project/storage_audits/server_storage_audit_实际时间戳.tar.gz
```

只下载这一份报告包，放到本地项目的 `results/`，告诉助手检查即可。包里没有模型、样本或原始数据，只有盘点结果。

若 SSH 断开，可以在平台允许的持久会话中执行；重复扫描只生成新报告，不会改动旧文件。第一次和最后一次报告都留着，以便前后比较。

## 报告内容

- `REPORT.md`：大小汇总、主实验最终模型检查、最大文件和建议流程。
- `summary.json`：类别统计、关键路径、原RGB来源、扫描错误、当前Slurm任务快照。
- `inventory.csv.gz`：所有扫描到的文件/链接、逻辑大小、实际分配字节（系统支持时）、修改时间、分类及理由。
- `cleanup_proposals.csv.gz`：候选/待核对文件，不是可以直接删除的清单。
- `backup_inventory.csv.gz`：备份优先级；尚未确认本地是否已有副本。
- `checkpoints.csv`：模型文件清单，便于逐实验核对最终/中间/试跑模型。
- `directory_sizes.csv`：前三层目录大小；不同层级有包含关系，不可直接相加。
- `sample_groups.json`：逐张PNG与对应NPZ/指标的配对情况。

## 保守分类规则

- `data/`、`pretrained/`：默认保留。新教师实验需要原parquet及latent缓存。
- 代码、论文、配置、日志、JSON/CSV证据：保留。
- 非smoke最终模型：保留；证据包并不包含其权重。
- 八个主实验seed1/2目录里的七位数字中间checkpoint：只有非空final在项目内时列候选。
- 原始重复的中间checkpoint：保留训练轨迹证据。
- 正式NPZ：保留；轨迹/smoke NPZ：待核对及备份。
- 数字命名生成PNG：只有同名NPZ头部、样本数、已完成ADM指标互相对应时列候选。没有读全NPZ或逐像素对比，不能把它理解为已经证明两份图片内容一致。
- 未知实验、archive、临时文件：待核对，不按后缀一刀切。
- 符号链接、junction不跟随；外部目标不扫描。
- 硬链接候选降级为待核对；删一个路径不一定释放空间。

## 后续约定

这轮仅提供盘点报告。收到报告后先确定保留与备份文件，再设计分批本地备份。无需SHA256时，备份验收使用相对路径、文件数、大小和可读取性；这些检查不等同完整逐字节一致性。所有清理动作在备份验收后单独进行。

清理之后再次运行相同命令，用新报告核对关键文件仍在、候选文件已移除、空间占用是否下降。报告中的文件系统剩余空间不等于个人存储配额，需结合平台配额显示判断。
