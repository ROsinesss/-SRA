# 线性REPA：弱约束与冲突处理，单seed增量实验

只增加两组，不改旧六组脚本、结果或论文。沿用已成功运行的离线环境与资源，不联网，不重新下载教师，不要求用户手动做哈希检查。

## 上传与提交

上传 `places365-gradient-pilot-upload-2026-10-09.tar.gz` 到服务器项目根目录，然后：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-gradient-pilot-upload-2026-10-09.tar.gz
sbatch scripts/places365_official_sit/slurm_gradient_pilot.sh
```

只提交一次，一张A100依次训练和评估两组。脚本直接调用 `/path/to/home/.conda/envs/mcr2diff/bin/python`，不使用容易失效的activate命令。

可选只检查路径/缓存/离线评估依赖，不训练：

```bash
/path/to/home/.conda/envs/mcr2diff/bin/python scripts/places365_official_sit/run_gradient_pilot.py --stage precheck
```

按提交返回的JOBID查看对应 `slurm-JOBID.out` 与 `.err`。发生超时或中断可再次提交同一脚本，恢复到最新完整100步checkpoint；失败的采样尝试可能重做。源码/资源变更会拒绝混合续跑，不要自行删除完成标记。

默认Slurm申请144小时，不等于耗时保证。沿用此前可运行的队列配置；若集群不接受该上限，按管理员允许值调整。冲突组需分别计算两种梯度，训练可能更慢；实际耗时看100步日志。保留至少30GiB空闲是建议而非已测峰值。

## 两个组

| 组名 | 系数 | 更新规则 |
|---|---:|---|
| linear_weak | 0.1 | 原始线性REPA，生成梯度+加权辅助梯度 |
| linear_conflict | 0.5 | 同一线性头，在累积完成后去掉辅助梯度中与FM梯度冲突的分量 |

两组均从原统一预训练权重开始，不从上一轮训练后的checkpoint接着训。seed0，1000 optimizer steps，microbatch8×accum32，lr2e-5，AdamW，FP32/TF32，blocks[2]。数据划分仍为每类64原图中的56训练、8留出，原图及翻转不跨集合。投影头维度768→768，固定本地DINOv2 ViT-B/14教师。其余训练/采样协议沿用 mechanism pilot，GPU跨环境不保证逐位一致。

原资源必须保留：`data/places365_geometry_pilot_spc64`，`pretrained/disploss_checkpoints/sit_b2_disploss.pt`，`pretrained/dinov2`，`pretrained/dinov2_vitb14_pretrain.pth`，ADM reference/graph，以及既有eval YAML指向的本地VAE。增量包不携带这些大文件。

## 冲突处理的确切含义

每个microbatch分别计算FM梯度和已乘λ的辅助梯度，各除以accum。累积满32个microbatch后，在生成目标和辅助目标共同作用的主干前缀参数上计算整体点积（不是逐层/逐tensor投影）。设累积FM梯度f、加权辅助梯度a：

```text
若 dot(f,a)<0 且 ||f||²足够非零：a' = a - dot(f,a)/||f||² * f
否则：a' = a
主干前缀梯度 = f + a'
后续层 = 原FM梯度
投影头 = 原加权辅助梯度
随后AdamW.step()
```

不把a'重新放大到原范数，也不反过来投影FM梯度。这会同时改变方向与强度，因此本轮不能独立确证方向因果；若有效，后续仍需更新强度匹配对照。AdamW会继续变换原始梯度，这不是“实际参数更新必然与FM同向”的保证。作为诊断控制，不主张新方法。

## 测量与结果

- `diagnostics_0000/0500/1000.json`：与旧面板一致的32张留出图、t=.1/.5/.9，记录FM/辅助loss、batch几何、**未经投影的**局部梯度关系。这里继续出现负余弦不表示实现错误。
- `gradient_0001.json`至`gradient_1000.json`：训练模式下每次累积更新的冲突标志、投影前后点积/范数/余弦/相对FM强度、移除范数与比例。每步混合随机t，不能冒充每个时刻的独立梯度估计。结合固定面板看时间差异。
- `probe.json`：相同新ridge从原始条件token读出教师信息。不是训练头分数、分类准确率或生成利用的直接证据。
- 两组各10K样本，raw model、Heun250、CFG1.5、sample seed42，FID主要，sFID/IS辅助。与旧五组协议一致，但单seed/10K小差异不作显著性结论。

统一命令 `sbatch scripts/places365_official_sit/slurm_gradient_pilot.sh` 产生以上全部结果。

结束后只需下载小包：

```text
results/places365_gradient_pilot_v1_ALL_RESULTS.tar.gz
```

最终主干和投影头保留在服务器，不放入下载小包：

```text
results/places365_gradient_pilot_v1/train/linear_weak/checkpoint_final.pt
results/places365_gradient_pilot_v1/train/linear_weak/projector_final.pt
results/places365_gradient_pilot_v1/train/linear_conflict/checkpoint_final.pt
results/places365_gradient_pilot_v1/train/linear_conflict/projector_final.pt
```

每组完成后先校验最终权重与小证据，再仅清理该组latest恢复权重和采样PNG/NPZ/导出临时权重。不清理final/head，不碰旧目录。pending记录支持清理中断后恢复。最终权重文件不含优化器，不能保证直接从final精确续训。

## 验证边界

本地 `python -m unittest tests.test_gradient_pilot tests.test_mechanism_pilot -v` 检查投影数学、累积顺序、真实tinyDiT CPU/CUDA、head/deep-tail不被投影、Adam/RNG/sampler断点恢复及中断清理。独立subagent已审查。完整SiT-B/2+DINO、A10040G峰值显存和新增双反传耗时仍需服务器运行确认。

开发用 `--stage smoke` 单独目录各2步，仍含全诊断/读出器，不测FID且保留调试权重；正常用户无需另跑这一模式。
