# 区域关系分强度干预 v1

仅冻结baseline/full分析，不训练生成模型、不采样、不写checkpoint、不删除旧数据。使用既有mcr2diff环境和离线DINO。依赖已运行的content_readability.py、noise_content_readout.py及其旧接口，增量上传包不替换旧代码。

## 输入

results/places365_teacher_mechanism_serial_v1/PROTOCOL.json，train/baseline、train/full的checkpoint_final.pt、metadata.json、TRAIN_DONE.json；data/places365_geometry_pilot_spc64；pretrained/dinov2与本地权重。保持原有路径。无需用户手工哈希校验，内部协议检查仍保留以防复用错误输入。

## 固定设计

- 中噪声t=.5、低噪声t=.9；conditional/unconditional；raw baseline/full；单训练seed与固定噪声stream0。
- 原fit每类16张分为8张确定干预方向、另8张拟合独立观察探针。测试仍为每类4张，共1460原图。任何测试目标不参与方向拟合/调参。
- h8输出（第9个block）16个固定空间位置，32维固定通道投影后直接ridge预测120个DINO原图区域关系。将ridge斜率换回原始隐藏坐标，对12288×120映射做SVD，固定前16方向；不按结果挑rank。
- 将图像相对fit类位置模板的分量沿选中方向压缩0/10/25/50/100%。百分比不是空间知识删除比例。只动16个位置，随机对照也只动相同位置，随机rank16方向固定三个seed7001/7002/7003，并逐图匹配隐藏扰动L2范数。
- 独立观察探针测h8/h11原图关系、较强模糊σ4关系、全局平均类别读出；同时测速度MSE、相对未干预MSE变化、速度输出变化能量、相对输出幅度、h8/h11实际变化。探针固定不随干预重新拟合。
- conditional与unconditional各自测真实配对速度x-noise的MSE；本轮不报告CFG合成速度或FID。
- 每个模型分别拟合自己的方向；相同压缩系数不代表两模型实际扰动相同，必须一起看实际范数，不能仅从跨模型原始MSE差判断依赖更强。

类位置模板在unconditional中也用真实标签作为诊断侧信息。方向是空间相关的混合表示，不是纯空间语义。独立读出并不能证明因果解耦；另报类别变化检测副作用。强档可能偏离训练分布。所有1460图都保留，不按目标方向是否有害筛图。随机方向平均先逐图，再做bootstrap；区间不代表训练seed不确定性，不作多重比较显著性宣称。

## 运行

上传包到项目根目录解压后：

```bash
sbatch scripts/places365_official_sit/slurm_relation_dose.sh
```

单卡任务先跑4类小规模GPU smoke，再正式8个单元。24小时是上限而非耗时承诺。日志每8张更新，支持完整单元级跳过；中断单元从头重做。重复提交受文件锁保护，输入或源码变化会拒绝复用。

仅预检查：`python scripts/places365_official_sit/relation_dose.py --stage precheck`

## 输出

下载 `results/places365_relation_dose_v1_RESULTS.tar.gz`。包含PROTOCOL、环境、8个单元逐图结果、SUMMARY、源码。`flow_mse_delta_target_minus_random` 正值表示目标扰动比随机对照更有害；`8_class_correct_minus_unperturbed` / `11_class_correct_minus_unperturbed` 负值表示分类下降。检查零档、范数匹配、独立关系误差是否上升后再解释速度结果。无模型训练/采样结论。

本地测试：`python -m unittest discover -s tests -p test_relation_dose.py`。实际完整DINO/服务器权重由GPU smoke验证。
