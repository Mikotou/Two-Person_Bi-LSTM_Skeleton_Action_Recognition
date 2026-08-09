# NTU RGB+D 120 骨架动作识别

[English version](./README.md)

本项目基于 **NTU RGB+D 120** 数据集实现仅使用骨骼数据的动作识别流程。V4.2 保留 V3.6 四流 Bi-LSTM 主干，并使用面向细粒度动作的并行滑窗局部 Bi-LSTM。

输入仅限 NTU 骨骼数据：

```text
3D 关节坐标 + 官方 bodyID + 关节 trackingState
```

`bodyID` 用于保持人物跨帧连续，`trackingState` 映射为 `0.0 / 0.5 / 1.0` 的关节置信度。不使用 RGB、深度、红外、光流、物体外观或 Kinect 原始关节朝向四元数。

---

## 1. V4.2 概览

当前模型：

```text
DualPathLocalSemanticBiLSTMClassifier
MODEL_VERSION = "v4.2"
DATA_VERSION = "v3.6"
```

V4.2 直接复用 V3.6 shard。在 GPU 上从已有 joint 实时构造每个人的 33 个手部、躯干、髋部、脚踝、脚部和角度关系，不重复保存关系张量。关系 token 通过 Cross-Attention 查询同一人物的关节并在每个人内部池化，再由共享 Bi-LSTM 编码重叠窗口中的均匀采样帧，最后与全局 Bi-LSTM 特征进行门控后期融合。

64 帧窗口、32 帧步长和 32 个采样帧借鉴 Sensors 2023 论文 *Human Interaction Classification in Sliding Video Windows Using Skeleton Data Tracking and Feature Extraction* 的滑窗 LSTM 流程。V4.2 将其改为共享双向 LSTM，同时保留完整序列的全局分支。

### 1.1 与 V3.1 对比

| 项目 | V3.1 | V3.6 |
|---|---|---|
| 人物连续性 | 使用逐帧文件顺序，身份可能交换 | 根据 NTU 官方 `bodyID` 固定人物槽位 |
| 关节可靠性 | 未建模 | `trackingState` 置信度 |
| 特征流 | joint、bone、interaction | joint、bone、interaction、orientation |
| 朝向信息 | 无 | 两个人物朝向、水平人物连线、相对朝向夹角 |
| 验证集划分 | 按类别随机抽样 | XSet 按 setup、XSub 按 subject 整组留出 |
| 评估指标 | 总体 Top-1 | 总体、单人、双人、归一化混淆矩阵 |
| 数据流程 | 大型 shard 和可选预加载 | Linux 多进程、长度分桶、worker 线程和预取调优 |

### 1.2 V4.2 之前的结果

| 协议 | V3.1 总体 | V3.6 总体 | V4.1 总体 | V4.1 单人 | V4.1 双人 |
|---|---:|---:|---:|---:|---:|
| XSet | 66.60% | 66.02% | 69.95% | 67.05% | 80.47% |
| XSub | 66.10% | 68.68% | 70.53% | 67.13% | 82.00% |

V4.2 在完成训练前不报告结果。V3.6 及后续版本使用了更严格的整组验证集划分，因此相对 V3.1 的变化也包含模型选择方式变化。

### 1.3 混淆矩阵分析

优点：

- 两种协议下的双人准确率都明显高于单人，这与显式交互关系和朝向设计的作用一致，但不能替代独立消融实验。
- 大幅度或姿态区分明显的动作较稳定，例如 `A009` 站起、`A055` 拥抱、`A097` 手臂画圈和 `A098` 手臂摆动。
- V4.1 的单人和双人准确率均高于 V3.6。

不足：

- 单人动作仍是总体准确率的主要瓶颈。朝向流仅在双人帧有效，因此不能直接补充单人的手部细节。
- 阅读、写字、手机/平板、OK/胜利手势、订书、折纸和魔方仍然较弱，原因是 25 关节骨骼缺少物体外观和精细手指信息。
- 剩余混淆主要包括写字/打字/手机、OK/胜利手势、纸张操作，以及放入/取出等时间顺序相反的动作。

详细输出：

- [XSet 归一化混淆矩阵](./outputs_v4.1/Xset/normalized_confusion_matrix.png)
- [XSub 归一化混淆矩阵](./outputs_v4.1/Xsub/normalized_confusion_matrix.png)
- [XSet 分组指标](./outputs_v4.1/Xset/official_test_group_metrics.csv)
- [XSub 分组指标](./outputs_v4.1/Xsub/official_test_group_metrics.csv)

---

## 2. 整体流程

```text
原始 NTU .skeleton 文件
-> 过滤 missing skeleton 样本
-> 官方 bodyID 跟踪和 trackingState 置信度
-> 官方 XSub / XSet 划分
-> 统一 [T, 2, 25, 3] 骨骼张量
-> joint、bone、interaction、orientation 四路特征
-> 置信度感知的 token self-attention 和池化
-> 四流 self-attention 融合
-> packed Bi-LSTM -> 全局 temporal attention
-> 33 个局部语义关系 -> Cross-Attention -> 每个人内部的关系池化
-> 64 帧滑窗 -> 32 个采样帧 -> 共享局部 Bi-LSTM
-> 窗口内和窗口间 attention -> 门控后期融合
-> 120 类动作预测
```

单人的 joint 和 bone 归一化使用 NTU 1 号关节（`SpineBase`）作为根节点：所有坐标减去根节点，再除以有效平均骨长。interaction 流则保留人物 2 相对人物 1 根节点的位置。

---

## 3. 特征设计

每个预处理样本包含：

| 特征 | 形状 | 内容 |
|---|---|---|
| `joint` | `[T, 2, 25, 6]` | 归一化 xyz + 一阶速度 |
| `bone` | `[T, 2, 25, 8]` | 向量、长度、速度、相邻骨骼余弦 |
| `interaction` | `[T, 51, 8]` | 根节点、对应关节和对应骨骼关系 |
| `orientation` | `[T, 4, 4]` | 两个人物朝向、人物连线、相对夹角 |
| `joint_confidence` | `[T, 2, 25]` | NTU 关节跟踪置信度 |
| `person_mask` | `[T, 2]` | 有效人物 |
| `orientation_mask` | `[T, 4]` | 有效朝向 token |

局部分支在运行时根据 `joint`、`joint_confidence` 和 `person_mask` 推导 `[T, 2, 33, 8]` 关系 token，不写入 shard，从而避免增加约 45% 的浮点输入数据。

### 3.1 Joint 和 Bone 流

joint 流使用归一化坐标和速度：

```text
[x, y, z, vx, vy, vz]
```

bone 流使用：

```text
[bone_dx, bone_dy, bone_dz, length, bone_vx, bone_vy, bone_vz, adjacent_cos]
```

### 3.2 Interaction 流

51 个 interaction token 包括：

```text
1 个根节点关系
25 个对应关节关系
25 个对应骨骼关系
```

每个 token 包含相对 xyz、距离、相对速度和一个额外值。对应骨骼 token 的额外值是方向余弦；根节点和关节 token 的额外值为 0。

### 3.3 Orientation 流

四个 token 分别表示：

```text
人物 1 相对人物 2 的面朝方向
人物 2 相对人物 1 的面朝方向
水平投影后的人物间距离和方向变化
两人的相对面朝夹角
```

人物朝向由肩部、髋部和躯干竖直方向共同建立，两人连线投影到身体水平面。只有两个人物和所需几何关系都有效时才启用该流。

### 3.4 置信度和 Mask

joint 直接使用原始置信度；bone 使用两个端点中的较小值；跨人物关系使用两个人中的较小值；orientation 先平均支撑躯干关节，再对跨人物 token 使用较小值。

置信度既缩放投影后的 token，也通过 `log(confidence)` 调整注意力池化分数。person、interaction、orientation、frame 和 padding mask 用于排除无效数据，避免其进入注意力、标准化和时间池化。

---

## 4. 模型结构

每帧首先得到四路特征：

```text
joint_frame
bone_frame
interaction_frame
orientation_frame
```

joint 和 bone 每帧各有 50 个 token，interaction 有 51 个 token，orientation 有 4 个独立投影的 token。每一路都执行 self-attention 和置信度感知池化。

四个 stream token 通过 stream-level self-attention 融合，同时保留各流原始特征，构成全局路径：

```text
concat[joint, bone, interaction, orientation, fused]
-> projection
-> packed Bi-LSTM
-> 全局 temporal attention -> [B, 256]
```

局部路径与其并行：

```text
归一化关节位置和速度
-> 每个人 33 个局部语义关系
-> 关系查询关节 Cross-Attention
-> 每个人内部的置信度感知关系池化 -> [B, T, 2, 64]
-> 64 帧窗口、32 帧步长，每窗最多均匀采样 32 个有效帧
-> 每个方向 32 个隐藏单元的共享 Bi-LSTM
-> 窗口内 attention、人物聚合和窗口间 attention -> [B, 64]
```

局部特征经过可学习的 64 维门控。分类器接收 `[global, gated_local, has_interaction]`，形状为 `[B, 321]`。

在默认的 120 类配置下，V4.2 共有 535,299 个可训练参数。

最近一次 forward 的池化权重保存在 `model.last_attention`。

---

## 5. 数据和验证集

预处理由 `data_preprocess.py` 完成，变长样本保存为 shard：

```text
ntu_preprocessed/<protocol>_v3.6/
  split_meta.pt
  shards/
    shard_00000.pt
    ...
```

shard 保存拼接后的特征、mask、offsets 和标签；样本 setup/subject ID 保存于 `split_meta.pt`。完成特征构建后，不重复保存原始骨骼和 body metadata。

已有兼容的 V3.6 shard 时，V4.2 不需要重新运行预处理。

验证集只从官方训练分区中选取：

```text
XSet -> 完整留出若干 setup
XSub -> 完整留出若干 subject
```

划分在接近目标验证比例的同时尽量保留类别覆盖。标准化统计量只使用最终训练子集计算。

---

## 6. 训练策略

运行：

```bash
python main.py
```

主要配置：

```text
batch_size = 64
hidden_size = 128
num_layers = 1
d_model = 64
local_d_model = 64
local_attn_nhead = 4
local_ffn_dim = 128
local_lstm_hidden_size = 32
local_lstm_num_layers = 1
local_window_size = 64
local_window_stride = 32
local_window_samples = 32
dropout = 0.3
lr = 1e-3
weight_decay = 1e-4
num_epochs = 100
early_stopping_patience = 6
val_fraction = 0.10
```

训练使用 AdamW、交叉熵、梯度裁剪和以验证损失为监控量的 `ReduceLROnPlateau`。按照验证 Top-1 选择最佳 checkpoint，准确率相同时使用更低的验证损失判断。连续 6 个 epoch 没有改进时早停。

每个 epoch 都记录训练集和验证集的总体、单人及双人 Top-1。选中的最佳模型最后只在官方测试集上评估一次。

---

## 7. 使用方法

在 `config.py` 中修改路径和协议：

```python
PROTOCOL = "ntu120_xset"  # 或 "ntu120_xsub"
CONFIG["raw_root"] = "./skeleton_data"
CONFIG["preprocess_save_root"] = "./ntu_preprocessed"
CONFIG["missing_file"] = "./NTU_RGBD120_samples_with_missing_skeletons.txt"
```

仅在不存在 V3.6 shard 时运行预处理，然后训练：

```bash
python data_preprocess.py
python main.py
```

---

## 8. 主要文件

```text
config.py              项目配置
skeleton_io.py         bodyID 解析、置信度、官方划分
feature_utils.py       mask、归一化、速度
joint_feature.py       joint 流
bone_feature.py        bone 流
interaction_feature.py interaction 和 orientation 流
local_semantic_feature.py 33 种关系的向量化构造
data_preprocess.py     并行预处理和 shard 保存
dataset.py             shard 读取、标准化、长度分桶、padding
model.py               全局—局部双路径分类器
engine.py              训练、分组指标、早停和测试
main.py                训练入口和输出保存
plots.py               曲线、混淆矩阵和指标 CSV
```

---

## 9. 输出文件

每个协议目录包含：

```text
outputs_v4.2/Xset/ 或 outputs_v4.2/Xsub/
  dual_path_local_semantic_<protocol>.pth
  training_history.png
  action_group_accuracy_history.png
  normalized_confusion_matrix.png
  normalized_confusion_matrix.csv
  official_test_group_metrics.csv
```

checkpoint 包含模型参数、类别映射、配置、标准化统计量、最佳验证 epoch/指标、官方测试总体/单人/双人指标、混淆计数、训练历史和双人动作类别 ID。
