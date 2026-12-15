# 输出扰动幅度匹配：教师可读方向 vs 随机方向

主问题不变：教师哪些内容进入主干计算，并如何影响生成。本次只控制上一轮的混淆因素——相同隐藏扰动不等于相同输出扰动。不新增训练、不采样、不删权重、不改论文。

## 固定设计

- 上一轮serial pilot的baseline/full/stop/mean/shuffle五个最终权重，raw model。
- 相同拟合图像、365张heldout原图、t=.1/.5/.9、条件/无条件分支、最后block11。
- 教师目标仍是归一化patch的image_mean和patch_residual，类-位置均值中心化，rank16，目标方向削弱系数.1/.25。不是纯语义/纯空间分离。
- 随机子空间固定3个seed，每图单独寻找削弱系数beta。所有方向仍从原h11经过真实LayerNorm/AdaLN/linear head产生输出，不直接缩放最终速度。

## 匹配的是哪一个量

每张图把完整4通道速度变化展平，匹配 `RMS(v_intervened - v_original)`。维度相同，因此等价于匹配输出变化L2范数。不是仅匹配batch均值，也不是匹配CFG混合输出或采样终点。

教师方向保留固定剂量。随机方向只调正向削弱系数，不使用正确速度、预测误差或教师读出误差选择beta。采用有限网格首个符号跨越区间加24轮二分；不假定响应全局单调。随机beta≤1，并限制实际隐藏变化≤原h范数5%。教师方向实际隐藏变化超过5%的样本也不进入主比较。

成功标准：输出RMS误差≤`1e-7 + 0.001 × 目标RMS`。目标RMS小于1e-6则不作有效匹配。记录目标/实际RMS、误差、beta、上限、成功标志和失败原因。网格未找到区间不意味着数学上不存在解，不会偷偷放宽上限或缩放最终输出。

对于每个目标/剂量，只有教师干预有效且三个随机对照**全部**匹配成功的共同图像子集进入双方比较。保存全部失败样本；覆盖率<95%标记LOW_COVERAGE_DO_NOT_GENERALIZE，零匹配则comparison=null，不伪造零效果。不要跨覆盖率不同的单元直接比较均值。

## 如何看结果

主比较是同一共同子集上的 `教师方向MSE变化 - 三个随机方向平均MSE变化`。在输出能量相等时，原来非负平方项的差异基本抵消，主要剩下与原预测误差的交叉项差异。

同时报告：

1. 实际配对MSE差及逐图bootstrap区间。
2. 输出变化平方项的残余差，避免小的匹配误差掩盖更小的效应。
3. 减去残余平方项后的校正差（应等于交叉项差）。
4. 两类内容相对未干预状态的读出损害（目标和随机分别报告），随机干预是否也破坏相同内容，双方实际隐藏变化幅度及匹配覆盖率。正的双方差值不自动意味着目标内容确实受损，须检查各自delta。

输出幅度匹配后隐藏幅度通常不相等，这是本次刻意改变的对照条件。匹配不使用truth；计算误差时才用真实插值速度。此分析不是梯度修正规则。

如果匹配后没有稳定差别，说明先前额外损害可能主要由输出更敏感解释，不能说教师无用。如果仍有差别、目标读出确实被削弱且对其他内容影响可分辨，才值得进一步对该内容/时间范围做实际采样干预。即使如此，本轮仍不是FID机制证明。

## 上传与提交

把 `places365-output-matched-content-upload-2026-10-12.tar.gz` 上传到项目根目录：

```bash
cd /path/to/mcr2diff_project
tar -xzf places365-output-matched-content-upload-2026-10-12.tar.gz
sbatch scripts/places365_official_sit/slurm_output_matched_content.sh
```

可选smoke（4类、rank8、t=.5，独立目录）：

```bash
sbatch --export=ALL,STAGE=smoke scripts/places365_official_sit/slurm_output_matched_content.sh
```

预检查：`python scripts/places365_official_sit/output_matched_content_audit.py --stage precheck`，在mcr2diff环境中执行。

沿用离线Python3.10.13、torch2.1.2、torchvision0.16.2、numpy1.26.3、timm1.0.27、本地DINO源码/权重、paired cache。需要上一轮final-hidden PROTOCOL和未改动代码、serial的五个final权重与metadata/TRAIN_DONE。无需optimizer、fork或新采样文件。压缩包只增加4个新文件，不覆盖旧依赖。

单A10040G串行30个cell。比上轮增加轻量输出头校准次数，未实测总耗时，不承诺具体小时数。Slurm一次申请24小时，超时后同脚本重提，已验收cell跳过。无模型文件新增；建议预留1–2GiB输出空间，不要求再留100GiB。

## 下载

成功末尾打印：`results/places365_output_matched_content_v1_RESULTS.tar.gz`。

只下载这一个包，包含逐图匹配记录、失败覆盖率、内容读出、误差分解、basis、协议、源代码与汇总。全部权重留服务器，不删除。

本地测试：`python -m unittest tests.test_output_matched_content -v`。固定随机源不保证跨硬件/框架版本bitwise一致。bootstrap仅为固定模型/噪声下图像不确定性，不代表训练重复性，也未做多重比较校正。
