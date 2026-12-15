# 内容可读性实验 v1

仅使用冻结的 baseline/full；不训练生成模型、不采样、不计算 FID、不写大型权重、不清理旧文件。小型 ridge 探针会拟合参数，最终仅保存逐图误差与汇总，不保存特征缓存。

## 输入和环境

在已有 mcr2diff 环境运行，不安装依赖、不联网。沿用 torch 2.1.2、numpy 1.26.3、timm 1.0.27 等服务器已有环境；实际版本写入 environment.json。
依赖此前已经运行成功的 noise_content_readout.py 及其本地模块。上传包是增量包，不是独立项目，不改这些旧代码。

- results/places365_teacher_mechanism_serial_v1/PROTOCOL.json
- 其 train/baseline 和 train/full 下 checkpoint_final.pt、metadata.json、TRAIN_DONE.json
- data/places365_geometry_pilot_spc64
- pretrained/dinov2 和 pretrained/dinov2_vitb14_pretrain.pth

程序沿用既有内部数据/来源身份检查，用户不需手工做 SHA256 校验。输入改变会停止，不能绕过后复用旧结果。

## 实验定义

正式划分沿用每类16张拟合、4张测试，共5840/1460个原图，flip配对不跨划分。单训练seed、单噪声stream0；同图噪声跨模型/时间一致。t=.1/.5/.9分别高/中/低噪声；h8/h11为零起算第9/12个block。含conditional/unconditional，额外保留当前加噪VAE patch作为低容量参考，不是信息上限。

教师在原始RGB分辨率上使用sigma=0/2/4像素高斯模糊，再经过原DINO预处理，不改裁剪、不量化回uint8。取归一化patch方向。目标包括三种图的120个区域关系、三种图的压缩patch向量，以及原图减模糊图的压缩向量。后者仅称高频变化敏感内容，不是纯细节；模糊图目标也不是纯语义。

区域关系直接由学生特征预测，不再从重建patch计算Gram。选固定4x4网格，所有模型用同一data-independent随机通道投影(32维，seed9021)，展平为512维输入。目标patch也使用固定32维投影，因此其结果只是压缩后的可读性。区域关系本身不压缩。ridge固定1，不用测试集调参；图像类别/位置均值仅用fit估计。含同类错配拟合、类位置模板、全局位置模板、同类错图目标以及关系的距离模板。

类别诊断用全局平均特征做固定ridge分类，含打乱训练标签对照。conditional类别可读性可能源于输入标签，不能当作额外语义。类均值控制在unconditional分支也使用真实标签作为诊断侧信息，不能称为无监督评估。

## 提交

上传压缩包到项目根目录并解压，然后：

```bash
sbatch scripts/places365_official_sit/slurm_content_readability.sh
```

同一个单卡任务先GPU smoke，成功后正式运行。24小时是队列上限，不是实测耗时；日志打印每个模型/噪声/条件单元。中断后重复提交会校验协议并跳过完整单元。教师目标会重新计算，不缓存大型文件。

仅预检查：`python scripts/places365_official_sit/content_readability.py --stage precheck`

## 下载与结果

下载 results/places365_content_readability_v1_RESULTS.tar.gz 即可，不要只下载_smoke包。包内有PROTOCOL、环境、teacher.json、12个正式单元、SUMMARY和源码快照。每个单元保留h8/h11/latent的逐图误差和分类正确性。SUMMARY中的baseline_minus_full_mse正值表示full更可读。区间按测试原图bootstrap，不代表训练seed不确定性；只作探索性比较，不按众多区间挑赢家。

不做因果使用、传播路径或生成收益断言。h8/h11可读性差异不等于信息被抹除。比较不同目标主要看相对模板表现，不直接比较不同尺度的原始MSE。

4×4稀疏格的120个关系仅代表所选区域，不能覆盖所有局部边界。固定32维投影和线性探针的负结果不能证明完整表示中没有该信息。

本地CPU测试：`python -m unittest discover -s tests -p test_content_readability.py`
