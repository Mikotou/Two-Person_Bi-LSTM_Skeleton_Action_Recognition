# NTU RGB+D 120 骨架动作识别

[English version](./README.md)

本项目基于 **NTU RGB+D 120** 数据集实现骨架动作识别流程。
代码读取原始 `.skeleton` 文件，构建三路特征，训练 self-attention + Bi-LSTM 分类模型，并使用 Top-1 accuracy 进行评估。

代码只使用 3D 关节点坐标：

```text
x, y, z
```

不使用 RGB 图像、深度图、光流、关节朝向或原始 body metadata。

现Top-1 acc: ```66.6%(Xset)``` 和 ```66.1%(Xsub)```

---

## 1. 项目概述

项目支持单人和双人样本。每个原始骨架序列都会转换成统一的双人张量：

```text
raw_x: [T, 2, 25, 3]
```

其中：

```text
T  = 帧数
2  = 最多两个人
25 = NTU 骨架关节点数
3  = xyz 坐标
```

主模型类是：

```text
ThreeStreamsSelfAttention_BiLSTM_Classifier
```

当前数据版本是：

```text
DATA_VERSION = "v3.1"
```

整体流程：

```text
原始 NTU .skeleton 文件
-> 过滤 missing skeleton 样本
-> 官方 XSub / XSet 划分
-> 统一双人 xyz 张量
-> joint、bone、interaction 三路特征
-> person mask 和 interaction mask
-> 大块 shard 存储
-> 只使用训练集统计量做标准化
-> 变长序列 batch padding
-> token self-attention
-> stream self-attention 融合
-> packed Bi-LSTM 时序建模
-> temporal attention pooling
-> 动作分类
```

---

## 2. 特征设计

每个预处理后的样本包含：

```text
joint:            [T, 2, 25, 6]
bone:             [T, 2, 25, 8]
interaction:      [T, 51, 8]
person_mask:      [T, 2]
interaction_mask: [T]
```

### 2.1 Joint Stream

文件：

```text
joint_feature.py
```

joint stream 使用归一化后的关节点坐标和一阶速度。

输入：

```text
raw_x:       [T, 2, 25, 3]
person_mask: [T, 2]
```

处理步骤：

```text
1. 每个人单独归一化。
2. 所有关节点减去 root joint。
3. 使用有效帧的平均骨长缩放坐标。
4. 计算一阶速度。
5. 拼接归一化 xyz 和速度。
6. 将无效 person frame 置零。
```

输出：

```text
joint: [T, 2, 25, 6]
```

特征通道：

```text
[x, y, z, vx, vy, vz]
```

### 2.2 Bone Stream

文件：

```text
bone_feature.py
```

bone stream 基于归一化后的关节点坐标构建。

处理步骤：

```text
1. 构建 25 个 NTU bone slot。
2. 计算 bone vector = joint - parent_joint。
3. 计算 bone length。
4. 计算一阶 bone velocity。
5. 计算 adjacent-bone cosine。
6. 拼接所有 bone 特征。
7. 将无效 person frame 置零。
```

输出：

```text
bone: [T, 2, 25, 8]
```

特征通道：

```text
[bone_dx, bone_dy, bone_dz, bone_length, bone_vx, bone_vy, bone_vz, adjacent_cos]
```

### 2.3 Interaction Stream

文件：

```text
interaction_feature.py
```

interaction stream 描述双人关系。只有同一帧中两个人都存在时才有效。

它包含 51 个 relation token：

```text
1  个 root-to-root relation token
25 个对应关节点 relation token
25 个对应骨骼 relation token
```

处理步骤：

```text
1. 使用同一个骨长 scale 归一化两个人。
2. 使用 person 1 的 root 作为坐标参考。
3. 计算 person 2 - person 1 的关节点关系。
4. 计算 person 2 - person 1 的骨骼关系。
5. 加入 distance、velocity 和 extra relation 值。
6. 将无效 interaction frame 置零。
```

输出：

```text
interaction: [T, 51, 8]
```

特征通道：

```text
[rel_x, rel_y, rel_z, distance, rel_vx, rel_vy, rel_vz, extra]
```

对于对应骨骼 token，`extra` 是两个人对应骨骼方向的 cosine similarity。对于 root 和 joint token，`extra` 为 0。

---

## 3. Mask 设计

代码使用 mask 区分真实数据、缺失 person、无效 interaction 和 padding frame。

### 3.1 Person Mask

文件：

```text
feature_utils.py
```

形状：

```text
person_mask: [T, 2]
```

定义：

```text
person_mask[t, p] = True  表示第 t 帧第 p 个人有非零关节点坐标
person_mask[t, p] = False 表示该 person 不存在或为零填充
```

用途：

```text
joint 和 bone 特征置零
joint 和 bone velocity 计算
standardization 统计
standardization 后重新置零
模型中的 joint 和 bone token mask
```

### 3.2 Interaction Mask

形状：

```text
interaction_mask: [T]
```

定义：

```text
interaction_mask[t] = person_mask[t, 0] and person_mask[t, 1]
```

用途：

```text
interaction 特征置零
interaction velocity 计算
interaction token mask
stream-level interaction mask
has_interaction 标记构建
```

### 3.3 Frame Mask

frame mask 在模型内部根据 padding 后的 sequence lengths 创建。

形状：

```text
frame_mask: [B, T_max]
```

定义：

```text
frame_mask[b, t] = True  表示 t < lengths[b]
frame_mask[b, t] = False 表示该帧是 padding
```

用途：

```text
token mask
stream mask
packed Bi-LSTM 输入
temporal attention pooling
排除 padding frame
```

---

## 4. 数据存储和读取

预处理入口：

```text
data_preprocess.py
```

运行：

```bash
python data_preprocess.py
```

输出目录：

```text
./ntu_preprocessed/<protocol>_<DATA_VERSION>/
```

例如：

```text
./ntu_preprocessed/ntu120_xset_v3.1/
```

保存文件：

```text
split_meta.pt
shards/
  shard_00000.pt
  shard_00001.pt
  ...
```

项目使用大块 shard 存储。每个 shard 会把多个变长样本沿时间维拼接起来，并保存 offsets 和 lengths 用于索引。

主要 shard 字段：

```text
joint_data
bone_data
interaction_data
person_mask_data
interaction_mask_data
offsets
lengths
labels
```

`dataset.py` 通过 `index_map`、`offsets` 和 `lengths` 读取单个样本。

标准化统计只来自实际训练子集。无效 person token 和无效 interaction frame 不参与统计。标准化后会再次应用 mask，保证无效特征仍为 0。

batch padding 后的形状：

```text
joint:            [B, T_max, 2, 25, 6]
bone:             [B, T_max, 2, 25, 8]
interaction:      [B, T_max, 51, 8]
person_mask:      [B, T_max, 2]
interaction_mask: [B, T_max]
lengths:          [B]
labels:           [B]
```

---

## 5. 模型算法

模型实现文件：

```text
model.py
```

输入：

```text
joint:       [B, T, 2, 25, 6]
bone:        [B, T, 2, 25, 8]
interaction: [B, T, 51, 8]
```

### 5.1 Token Self-Attention

joint 和 bone 每帧会 reshape 成 50 个 token：

```text
2 persons * 25 joints = 50 tokens
```

interaction stream 本身有 51 个 relation token。

每一路 stream 使用：

```text
linear projection
token identity embeddings
multi-head self-attention
masked attention pooling
```

token identity embeddings 包括：

```text
absolute token embedding
local joint / bone / relation id embedding
person embedding，用于 joint 和 bone token
relation type embedding，用于 interaction token
```

### 5.2 Stream Self-Attention Fusion

对每一帧，模型构建三个 stream token：

```text
joint_frame
bone_frame
interaction_frame
```

stream fusion 模块对这三路 stream 做 self-attention。当前帧不是有效双人帧时，interaction stream 会被 mask 掉。

### 5.3 Temporal Modeling

模型保留每一路 stream-specific feature 和融合后的 feature：

```text
concat[joint_frame, bone_frame, interaction_frame, fused_frame]
```

之后执行：

```text
linear projection
packed Bi-LSTM
temporal attention pooling
```

packed sequence 让 Bi-LSTM 忽略 padding frame。

### 5.4 Classification

最终时序特征会拼接一个二值标记：

```text
has_interaction
```

该标记表示样本中是否至少存在一个有效双人 interaction frame。

输出：

```text
logits: [B, 120]
```

最近一次 forward 的 attention 权重保存在：

```python
model.last_attention
```

---

## 6. 训练策略

训练入口：

```bash
python main.py
```

训练流程：

```text
1. 从 split_meta.pt 读取预处理元数据。
2. 可选预加载所有 shard block。
3. 将官方训练样本按类别划分为 train 和 validation。
4. 计算只基于 train 的标准化统计量。
5. 构建 train、validation 和 official test dataloader。
6. 使用 cross-entropy loss 训练。
7. 使用 AdamW 更新参数。
8. 使用 max_norm = 5.0 做 gradient clipping。
9. 使用 ReduceLROnPlateau 调整学习率。
10. 根据 validation Top-1 accuracy 选择最好模型。
11. validation loss 作为并列时的判断标准。
12. 只在 official test set 上评估一次选中的模型。
13. 保存 checkpoint 和训练曲线。
```

主要配置：

```text
batch_size = 64
num_epochs = 30
hidden_size = 128
d_model = 64
dropout = 0.3
lr = 1e-3
weight_decay = 1e-4
val_fraction = 0.10
use_standardization = True
```

---

## 7. 使用方法

在 `config.py` 中修改路径和协议：

```python
PROTOCOL = "ntu120_xset"  # 或 "ntu120_xsub"
CONFIG["raw_root"] = "./skeleton data"
CONFIG["preprocess_save_root"] = "./ntu_preprocessed"
CONFIG["missing_file"] = "./NTU_RGBD120_samples_with_missing_skeletons.txt"
```

预处理：

```bash
python data_preprocess.py
```

训练和评估：

```bash
python main.py
```

查看输出：

```text
outputs_v3.1/Xset/
outputs_v3.1/Xsub/
```

主要 checkpoint：

```text
two_person_bilstm_<protocol>.pth
```

---

## 8. 主要文件

```text
config.py              项目配置
skeleton_io.py         .skeleton 解析、官方划分、label 映射
feature_utils.py       mask、归一化、速度
joint_feature.py       joint stream 构建
bone_feature.py        bone stream 构建
interaction_feature.py interaction stream 构建
data_preprocess.py     预处理和 shard 保存
dataset.py             dataset 读取、标准化、padding
model.py               三路 self-attention + Bi-LSTM 分类模型
engine.py              训练、验证和测试循环
main.py                训练入口
plots.py               训练曲线绘制
```

---

## 9. 输出文件

预处理后：

```text
ntu_preprocessed/<protocol>_v3.1/
  split_meta.pt
  shards/
    shard_00000.pt
    shard_00001.pt
    ...
```

训练后：

```text
outputs_v3.1/Xset/
outputs_v3.1/Xsub/
```

保存的 checkpoint 字段：

```text
model_state_dict
action_to_class
class_to_action
num_classes
protocol
config
standardization_stats
best_val_acc
best_val_loss
best_epoch
final_official_test_loss
final_official_test_acc
history
model_name
```
