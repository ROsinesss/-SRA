"""
从完整 ImageNet latents 中提取 50 类子集
==========================================
类别选取: random.shuffle(seed=42) 取前 50 个
标签重映射: 原始 0-999 → 新 0-49
输出: data/imagenet_latents_50/{latents.npy, labels.npy, class_mapping.json}
"""

import os
import json
import numpy as np

# ============================================================================
# 配置
# ============================================================================
SEED = 42
NUM_CLASSES = 50
SRC_DIR = "./data/imagenet_latents"
DST_DIR = "./data/imagenet_latents_50"

# ============================================================================
# 1. 随机选取 50 个类别 (可复现)
# ============================================================================
rng = np.random.RandomState(SEED)
all_classes = list(range(1000))
rng.shuffle(all_classes)
selected_classes = sorted(all_classes[:NUM_CLASSES])

print(f"选取的 {NUM_CLASSES} 个类别: {selected_classes}")

# ============================================================================
# 2. 加载完整数据
# ============================================================================
print(f"加载完整 latents: {SRC_DIR}/latents.npy ...")
latents = np.load(os.path.join(SRC_DIR, "latents.npy"))
labels = np.load(os.path.join(SRC_DIR, "labels.npy"))
print(f"完整数据: latents {latents.shape}, labels {labels.shape}")
print(f"标签范围: {labels.min()} - {labels.max()}")

# ============================================================================
# 3. 筛选属于选定类别的样本
# ============================================================================
mask = np.isin(labels, selected_classes)
sub_latents = latents[mask]
sub_labels = labels[mask]
print(f"筛选后: {sub_latents.shape[0]} 样本 (原始 {latents.shape[0]})")

# 释放完整数据内存
del latents, labels

# ============================================================================
# 4. 重映射标签: 原始类别 ID → 0..49
# ============================================================================
class_mapping = {int(orig): new for new, orig in enumerate(selected_classes)}
new_labels = np.array([class_mapping[int(l)] for l in sub_labels], dtype=np.int32)
print(f"重映射后标签范围: {new_labels.min()} - {new_labels.max()}")

# 验证
assert new_labels.min() == 0
assert new_labels.max() == NUM_CLASSES - 1
assert len(np.unique(new_labels)) == NUM_CLASSES

# ============================================================================
# 5. 保存
# ============================================================================
os.makedirs(DST_DIR, exist_ok=True)

print(f"保存 latents 到 {DST_DIR}/latents.npy ...")
np.save(os.path.join(DST_DIR, "latents.npy"), sub_latents)

print(f"保存 labels 到 {DST_DIR}/labels.npy ...")
np.save(os.path.join(DST_DIR, "labels.npy"), new_labels)

# 保存类别映射 (方便之后提取真实图像)
mapping_path = os.path.join(DST_DIR, "class_mapping.json")
with open(mapping_path, "w") as f:
    json.dump({
        "seed": SEED,
        "num_classes": NUM_CLASSES,
        "selected_classes": selected_classes,
        "original_to_new": class_mapping,
    }, f, indent=2)
print(f"类别映射保存到 {mapping_path}")

# 统计每类样本数
unique, counts = np.unique(new_labels, return_counts=True)
print(f"\n每类样本数统计:")
print(f"  总样本数: {len(new_labels)}")
print(f"  平均每类: {len(new_labels) / NUM_CLASSES:.0f}")
print(f"  最少: {counts.min()}, 最多: {counts.max()}")
print("\n完成!")
