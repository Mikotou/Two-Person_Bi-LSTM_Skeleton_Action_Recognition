# SCORIA-BiLSTM

[English](./README.md) · 简体中文 · [骨骼数据下载与预处理](#数据集与预处理)

**SCORIA-BiLSTM 只用三维骨骼数据，就能识别 120 类动作。** 这个 PyTorch 模型最多跟踪两个人，每人 25 个关节。它根据关节坐标和跟踪置信度，为整段序列预测一个动作类别，无需 RGB 画面或深度图。

握手和击掌时，两只手相遇的高度通常不同。模型既看手的位置和手肘弯曲的角度，也看两个人在整个过程中如何移动。

![模型总览。全局分支提取整体运动，局部分支提取关节关系，两者经过门控融合后预测 120 类动作。](./docs/figures/scoria-overview.png)

## 在 NTU RGB+D 120 上的表现

模型共有 **532,098 个可训练参数**。跨采集设置测试（XSet）检验模型能否适应新的拍摄设置。跨受试者测试（XSub）检验模型能否识别训练时没见过的人做出的动作。

| 官方测试结果 | XSet | XSub |
| --- | ---: | ---: |
| 全部 120 类动作 | **71.77%** | **71.56%** |
| 单人动作（94 类） | 69.15% | 68.27% |
| 双人动作（26 类） | **81.28%** | **82.62%** |
| 测试样本数 | 59,477 | 50,919 |

每次预测都从全部 120 类动作中选择。Top-1 准确率指得分最高的动作与真实标签一致的样本比例。单人和双人两行按真实动作类别分别统计。

在 XSet 上，模型正确识别了 **412/504** 段握手和 **449/492** 段击掌。这两类动作都有误判，但没有互相混淆。

细微的手势更难区分。490 段胜利手势中，模型只认对了 120 段，另有 206 段被判成了“OK”。

<details>
<summary>模型容易混淆哪些动作？</summary>

箭头从真实动作指向预测动作。例如，胜利手势被误判为“OK”的比例，在 XSet（蓝色）中为 42.0%，在 XSub（绿色）中为 26.4%。

![九组常见误判，包括把写字识别成使用手机、把穿鞋识别成脱鞋。](./docs/figures/confusion-pairs.png)

</details>

## 模型如何识别动作

程序按人体 ID 跨帧跟踪，最多保留两个人，优先选择出现帧数多的 ID。跟踪越不稳定的关节，权重越低。总览图中的 **g** 代表全局运动，**l** 代表局部动作，**h** 表示是否至少有一帧同时出现两个人。

- **全局分支**分别提取关节位置与速度、骨骼几何、两人的相对运动和身体朝向。注意力机制先融合每一帧的四路信息，双向 LSTM 再从前后两个方向读取序列，最后通过时间注意力汇总为 256 维特征。
- **局部分支**为每个人计算 27 组关节对关系和 6 个关节角度。交叉注意力将这 33 种关系与 25 个关节关联起来，再用宽度为 3、5、9 帧的时间卷积捕捉快慢不同的变化。
- **门控融合**根据这三项输入，分别调节 64 维局部特征的权重。分类器将加权后的局部特征、256 维全局特征和双人同帧标记拼在一起，输出 120 个动作分数。

<details>
<summary>查看完整架构图和特征维度</summary>

SCORIA-BiLSTM 的全称是 *Skeleton Confidence- and Orientation-aware Relational Interaction Attention BiLSTM*。

![完整架构图。四路全局输入与局部关系分支并行计算，经过多尺度时间卷积和门控融合后完成分类。](./docs/figures/scoria-architecture.png)

| 阶段 | 特征维度与计算过程 |
| --- | --- |
| 每帧输入 | 关节 `2 × 25 × 6`，骨骼 `2 × 25 × 8`，交互 `51 × 8`，朝向 `4 × 4` |
| 全局分支 | 4 个 64 维向量和 1 个融合向量拼成 320 维，投影为每帧 64 维，最后汇总为每段 256 维 |
| 局部分支 | 每人 33 种关系，每种 8 维，通过 4 头交叉注意力关联 25 个关节，最后汇总为每段 64 维 |
| 分类器 | 256 + 64 + 1 → 321 → 128 → 120 |

关节和骨骼使用以人体为中心的坐标系。交互与朝向保留了两人之间的相对几何关系，4 个朝向特征各有独立的投影网络。局部分支使用人体坐标系下的关节特征，不再对其应用训练集均值和标准差。

[可编辑架构图](./docs/figures/scoria-architecture.drawio) · [模型实现](./model.py)

</details>

## 项目结构

| 想了解什么 | 对应文件 |
| --- | --- |
| 配置实验、读取骨骼数据 | [config.py](./config.py) · [skeleton_io.py](./skeleton_io.py) |
| 构造四路输入特征 | [feature_utils.py](./feature_utils.py) · [joint_feature.py](./joint_feature.py) · [bone_feature.py](./bone_feature.py) · [interaction_feature.py](./interaction_feature.py) |
| 预处理、划分验证集、组装批次 | [data_preprocess.py](./data_preprocess.py) · [data_utils.py](./data_utils.py) · [dataset.py](./dataset.py) |
| 构造局部关系、融合两条分支 | [local_semantic_feature.py](./local_semantic_feature.py) · [model.py](./model.py) |
| 训练、评估、绘制结果图 | [main.py](./main.py) · [engine.py](./engine.py) · [plots.py](./plots.py) |

## 快速开始

仓库提供训练和评估代码，不含数据集和预训练权重。请在 Python 3.10 环境中安装依赖。

```bash
python -m pip install torch numpy matplotlib tqdm
```

### 无需数据即可检查模型

在仓库根目录启动 Python，运行以下代码。

```python
from main import build_model

model = build_model(num_classes=120, device="cpu")
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

这段代码会建立一个随机初始化的模型并统计可训练参数，预期输出为 `532098`。

## 数据集与预处理

[NTU RGB+D 120](https://arxiv.org/abs/1905.04757) 收录了 106 名受试者在 32 种采集设置下完成的 120 类动作，共 114,480 段记录。本项目只需要 `.skeleton` 文件，其中每一帧都记录了每人 25 个关节的三维坐标和跟踪状态。

### 下载两份骨骼数据

[数据集作者](https://github.com/shahroudy/NTURGB-D#how-to-download-the-datasets)在 Google Drive 上提供了两个压缩包。**要复现完整的 NTU RGB+D 120 实验，两份都要下载。** 下载前请阅读 [NTU 的使用条款](https://rose1.ntu.edu.sg/dataset/actionRecognition/)。

- **第一部分**（约 5.8 GB）· [nturgbd_skeletons_s001_to_s017.zip](https://drive.google.com/file/d/1CUZnBtYwifVXS21yVg62T-vrPVayso5H/view)
- **第二部分**（约 4.5 GB）· [nturgbd_skeletons_s018_to_s032.zip](https://drive.google.com/file/d/1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w/view)

将两个压缩包各解压一次，放到 `./skeleton_data/` 下。程序会搜索所有子目录，可以保留解压后的文件夹结构。请保留原始文件名，程序会从中读取动作类别和划分数据集所需的编号。如果数据放在其他位置，修改 [config.py](./config.py) 中的 `raw_root` 即可。

### 生成训练特征

1. 在 [config.py](./config.py) 中将 `PROTOCOL` 设为 `"ntu120_xset"` 或 `"ntu120_xsub"`。
2. 确认 `raw_root` 下能找到两个压缩包中的骨骼文件。重建时，脚本会先写完新缓存再替换旧缓存，请为两份缓存预留磁盘空间。
3. 在仓库根目录运行预处理脚本。

```bash
python data_preprocess.py
```

[预处理脚本](./data_preprocess.py)会跳过[清单中骨骼缺失或不完整的 535 段记录](./NTU_RGBD120_samples_with_missing_skeletons.txt)。对于每段序列，程序最多跟踪两个人，把跟踪状态转换为置信度，再生成关节、骨骼、交互和朝向四路特征。

训练前，先核对终端输出的 `Total samples` 和 `Train/Test`。如果与下表不符，请检查是否漏解压、重复解压，或有解析失败的记录写入 `bad_files.txt`。

| 协议 | 训练集 | 测试集 | 合计 |
| --- | ---: | ---: | ---: |
| XSet | 54,468 | 59,477 | 113,945 |
| XSub | 63,026 | 50,919 | 113,945 |

<details>
<summary>一个骨骼文件怎样变成训练样本？</summary>

- 以 `S001C001P001R001A001.skeleton` 为例，它表示第 1 种采集设置、第 1 台相机、第 1 位受试者、第 1 次录制和第 1 类动作。XSet 用偶数编号的采集设置训练，奇数编号的采集设置测试。XSub 使用[训练受试者名单](./skeleton_io.py)划分，名单外的受试者用于测试。
- 三种跟踪状态分别映射为 0、0.5 和 1 的置信度。关节和骨骼特征以每帧的骨盆位置为原点，整段序列共用一套人体坐标轴和尺度。交互与朝向特征保留两人之间的相对几何关系。
- 不同协议和数据版本的缓存分别保存在 `./ntu_preprocessed/` 下。`split_meta.pt` 记录标签和划分索引，`shards/*.pt` 保存特征、置信度和掩码。部分文件解析失败时，原因会写入 `bad_files.txt`。如果没有可用样本，脚本会报错并保留旧缓存。

</details>

## 训练与评估

保持刚才的协议设置，运行下面的命令。如果内存有限，可先在 `config.py` 中将 `"preload_shards"` 设为 `False`。

```bash
python main.py
```

要评估另一种协议，请切换 `PROTOCOL`，再依次运行预处理和训练脚本。

训练优先使用 CUDA，没有可用 GPU 时使用 CPU。模型权重、训练曲线、混淆矩阵和测试指标保存在 `save_dir` 下的 `Xset/` 或 `Xsub/` 目录中。

<details>
<summary>训练和测试如何分开？</summary>

程序在各自的训练集内做四折验证，按采集设置或受试者整组留出，每折独立计算标准化统计量。

最终训练轮数取四折最佳轮数的中位数并四舍五入，每轮学习率取该轮各折可用学习率的中位数。两种协议都重新初始化模型，在各自的完整训练集上训练 37 轮，最后各评估一次官方测试集。

</details>

图示和误分类分析取自华沙理工大学 2026 年本科毕业论文 *Spatio-temporal data sequence analysis applied to human action recognition in video* 的图 4.1、图 6.1 和图 8.6，部分标注按代码实现调整。
