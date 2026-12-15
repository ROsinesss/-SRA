# 单seed完整白化教师目标对照

只新增一组whiten_full，复用baseline/full评估。不做RARE目标层选择、token加权、空间归一化、卷积头或撤除，因此不是完整RARE复现。

## 唯一方法变量

仍取冻结DINOv2-B/14最后一层原始LayerNorm patch特征(256×768)，对每个token做固定全维ZCA：`(z-mu) W`。训练侧既有fit原图5840张的全部256token估计总体均值/协方差，float64累计。小特征值下限为最大特征值的1e-4，不降维，保持投影头768维和旧MLP形状不变。ZCA是正则化白化，小特征值方向不承诺精确单位方差。统计量冻结、不接触测试图、不按FID调白化参数。

## 匹配设置

直接复用旧serial.train，SiT h8、seed0、1000步、microbatch8×累积32、AdamW lr2e-5/weight_decay0、辅助cosine权重0.5，全程不撤除。共同初始权重 `pretrained/disploss_checkpoints/sit_b2_disploss.pt`，不是从最终baseline继续训练。模型/优化器初始化、采样器、训练RNG恢复与原full一致。只有DinoTeacher输出被包装为白化目标。保留final、500步fork、latest优化器、投影头和白化矩阵，不清理文件。

最终10K采样，seed42、cycle类别、250步Heun、CFG1.5且前三通道、raw模型，ADM FID/sFID/IS，匹配旧serial实验。baseline/full直接复用既有DONE和指标，源码、初始化、数据及评估协议不一致会停止。只有1个新训练seed，不扩展读出/几何实验。

## 前置文件

沿用现有mcr2diff环境(torch2.1.2、numpy1.26.3等)，无需联网或安装。需要：

- results/places365_teacher_mechanism_serial_v1 的PROTOCOL、baseline/full训练权重/metadata/TRAIN_DONE，以及eval/baseline、eval/full的DONE与原路径指标JSON。
- data/places365_geometry_pilot_spc64；pretrained/dinov2源码和dinov2_vitb14_pretrain.pth。
- 共同初始化权重，以及原eval YAML对应本地VAE、ADM reference/graph。
- 已有noise_content_readout.py、teacher_mechanism_serial.py及其模块。

## 运行与下载

```bash
sbatch scripts/places365_official_sit/slurm_whiten_full.sh
```

单A100任务串行跑2步GPU smoke，再估计正式白化统计、1000步训练、10K评估和打包。24小时是排队时间上限，非实测ETA。预计会额外占用数GB以上（优化器、fork/final、生成样本）；不会清理已有实验。训练中断保留最新优化器和RNG可恢复，采样中断则新建attempt重新采样，避免伪恢复。不要并行重复提交。

下载 `results/places365_whiten_full_v1_RESULTS.tar.gz`。SUMMARY给出baseline/full/whiten_full三组指标及差值，包含统计量、日志、来源与评估收据，不包含大型生成模型权重。模型权重留服务器供后续分析。

单独命令：`python scripts/places365_official_sit/whiten_full.py --stage precheck`；阶段还支持train/eval/collect。

比较结论仅为该单seed短程设置下的白化效果。白化改变目标方向与条件数，不能据FID单点变化宣称机制已被证明。GPU数值不保证跨硬件逐bit一致。

本地测试：`python -m unittest discover -s tests -p test_whiten_full.py`
