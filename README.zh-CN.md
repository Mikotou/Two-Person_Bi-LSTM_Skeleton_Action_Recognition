# 双人 Bi-LSTM 骨骼动作识别 V4.5

[English version](./README.md)

本项目仅使用 NTU RGB+D 120 骨骼数据。V4.5 保留 V4.1 全局—局部分类模型、序列级人体坐标系和交互流旋转增强，并恢复四折协议分组验证。

## 1. V4.5 概览

```text
MODEL_VERSION = "v4.5"
DATA_VERSION = "v4.5"
```

相对 V4.1 的变化：

- joint、bone 和局部语义几何使用每个人物整段序列共享的置信度加权人体坐标系。
- 训练期随机旋转 interaction 的关系向量和速度向量。
- 四折协议分组验证负责选择训练轮数和学习率计划。
- 随后新建模型，在完整官方训练分区上从头训练。
- 最终训练结束后只评估一次官方测试分区。

V4.5 保持 V4.1 的交叉熵目标，不包含 V4.3 原型对比损失代码。

### 参考结果

| 协议 | V3.1 | V3.6 | V4.1 | V4.4 单次划分 | V4.5 四折 |
|---|---:|---:|---:|---:|---:|
| XSet | 66.60% | 66.02% | 69.95% | 70.12% | **71.77%** |
| XSub | 66.10% | 68.68% | 70.53% | 70.08% | **71.56%** |

V4.5 在 XSet 上的单人/双人准确率为 69.15%/81.28%，在 XSub 上为 68.27%/82.62%。XSet 的选择折确定性复现了之前的四折实验；由于完整流程与版本标识现已统一，结果仍以 V4.5 单独记录。

## 2. 模型

```text
joint [B,T,2,25,6] ----------- self-attention -> [B,T,64] --+
bone [B,T,2,25,8] ------------ self-attention -> [B,T,64] --+
interaction [B,T,51,8] ------- self-attention -> [B,T,64] --+-> stream attention -> fused [B,T,64]
orientation [B,T,4,4] -------- self-attention -> [B,T,64] --+

[四个流特征 + fused frame] -> concat [B,T,320] -> project [B,T,64]
                           -> Bi-LSTM -> temporal attention -> [B,256]

joint geometry -> 每人33个关系 -> cross-attention
               -> 3/5/9时间卷积 -> 局部时间attention -> [B,64]

[全局256, 门控局部64, 交互标记1] -> classifier -> 120类
```

默认模型有 532,098 个可训练参数。官方 Body ID 槽位、置信度 mask、packed Bi-LSTM 和 V4.1 局部语义路径保持不变。

## 3. 人体坐标系

预处理为每个人物序列建立稳定的身体坐标基与尺度：

- 原点：每一帧中 `SpineBase`、`HipLeft` 和 `HipRight` 的置信度加权中心。
- 竖直轴：骨盆原点指向 `SpineShoulder`。
- 水平轴：肩部与髋部方向的置信度加权结果。
- 前向轴：水平轴与竖直轴的叉积。
- 尺度：有效骨骼长度的置信度加权均值。

所有帧使用同一套坐标基与尺度，而原点随该帧骨盆位置平移。joint 速度、bone 特征和 33 个局部关系从规范化几何计算。interaction 和 orientation 保留摄像机坐标方向；interaction 还会平移到人物 1 的 SpineBase，并按有效平均骨长缩放。

V4.5 与 V4.4 的特征结构相同，但程序会严格检查数据版本号，因此需要重新运行一次预处理生成 V4.5 shard。

## 4. 选择训练与最终训练

模型选择只在官方训练分区内部进行四折分组：

- XSet：将16个官方训练 setup 分成四折。
- XSub：将53个官方训练 subject 尽量均匀地分成四折。
- 程序根据样本数和类别分布选择分折方案。
- 每个训练 setup 或 subject 恰好作为一次验证组。

每一折只用该折训练子集计算标准化统计。验证损失控制学习率调度，验证 Top-1 选择最佳 epoch。

选择完成后：

1. 四折最佳 epoch 的中位数作为最终训练轮数。
2. 每一轮取各折实际学习率的中位数，形成最终计划。
3. 新建模型，在完整官方训练分区上从头训练。
4. 使用完整官方训练分区重新计算标准化统计。
5. 最终模型只在官方测试分区评估一次。

最终训练不会继承任何折模型的权重。四折验证负责选择训练过程，最终训练使用全部官方训练样本。

## 5. 运行

在 `config.py` 中设置协议：

```python
PROTOCOL = "ntu120_xset"  # 或 "ntu120_xsub"
MODEL_VERSION = "v4.5"
DATA_VERSION = "v4.5"
```

生成 V4.5 数据并训练：

```bash
python data_preprocess.py
python main.py
```

主要配置：

```python
"cross_validation_folds": 4,
"fold_search_candidates": 4096,
"interaction_yaw_augmentation_degrees": 30.0,
"interaction_pitch_augmentation_degrees": 15.0,
"num_epochs": 100,
"early_stopping_patience": 6,
```

## 6. 输出

```text
outputs_v4.5/Xset/ 或 outputs_v4.5/Xsub/
  fold_1/ ... fold_4/
    training_history.png
    action_group_accuracy_history.png
    best_validation_group_metrics.csv
    best_validation_<setup|subject>_accuracy.csv
  cross_validation_summary.csv
  cross_validation_summary.png
  final_learning_rate_schedule.csv
  final_training_history.png
  final_action_group_accuracy_history.png
  normalized_confusion_matrix.png
  normalized_confusion_matrix.csv
  official_test_group_metrics.csv
  official_test_setup_accuracy.csv
  official_test_subject_accuracy.csv
  dual_path_local_semantic_<protocol>.pth
```

checkpoint 保存全部折历史和验证组 ID、最终学习率计划、完整训练历史、官方测试指标、类别映射、配置和标准化统计。

## 7. 主要文件

```text
skeleton_io.py             NTU读取、官方Body ID和协议划分
feature_utils.py           V4.5人体坐标系、速度和归一化
joint_feature.py           joint流
bone_feature.py            bone流
interaction_feature.py     interaction与orientation流
local_semantic_feature.py  33个局部语义关系
data_preprocess.py         并行预处理和V4.5 shard
data_utils.py              协议分组四折验证
dataset.py                 shard、标准化、padding与sampler
model.py                   V4.5使用的V4.1全局—局部分类器
engine.py                  折训练、完整训练与评估
main.py                    V4.5流程与输出
plots.py                   曲线、混淆矩阵与CSV
```
