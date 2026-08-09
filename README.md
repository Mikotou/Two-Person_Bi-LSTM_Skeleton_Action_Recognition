# NTU RGB+D 120 Skeleton Action Recognition

[中文版本](./README.zh-CN.md)

This project implements a skeleton-only action recognition pipeline for the **NTU RGB+D 120** dataset. V4.2 keeps the V3.6 four-stream Bi-LSTM backbone and uses a parallel sliding-window local Bi-LSTM for fine-grained actions.

The input is limited to NTU skeleton data:

```text
3D joint coordinates + official bodyID + joint trackingState
```

`bodyID` preserves person identity across frames. `trackingState` is mapped to joint confidence values `0.0 / 0.5 / 1.0`. RGB, depth, infrared, optical flow, object appearance, and Kinect joint-orientation quaternions are not used.

---

## 1. V4.2 Summary

Current model:

```text
DualPathLocalSemanticBiLSTMClassifier
MODEL_VERSION = "v4.2"
DATA_VERSION = "v3.6"
```

V4.2 reuses V3.6 shards. It builds 33 intra-person hand, body, hip, ankle, foot, and angle relations on the GPU without storing redundant relation tensors. Relation tokens query same-person joints through cross-attention and are pooled within each person. A shared Bi-LSTM encodes uniformly sampled frames from overlapping windows before gated late fusion with the global Bi-LSTM feature.

The 64-frame window, 32-frame stride, and 32 sampled frames adapt the sliding-window LSTM procedure in *Human Interaction Classification in Sliding Video Windows Using Skeleton Data Tracking and Feature Extraction* (Sensors, 2023). V4.2 uses a shared bidirectional LSTM and keeps the complete-sequence global branch.

### 1.1 Compared with V3.1

| Item | V3.1 | V3.6 |
|---|---|---|
| Person continuity | Per-frame file order; identity may swap | Stable slots from official NTU `bodyID` |
| Joint reliability | Not modeled | `trackingState` confidence |
| Feature streams | Joint, bone, interaction | Joint, bone, interaction, orientation |
| Orientation | None | Two facing tokens, horizontal inter-person direction, relative facing angle |
| Validation split | Class-stratified random samples | Held-out setup for XSet; held-out subject for XSub |
| Evaluation | Overall Top-1 | Overall, single-person, two-person, normalized confusion matrix |
| Data pipeline | Large shards with optional preload | Linux multiprocessing, length buckets, worker thread/prefetch tuning |

### 1.2 Results before V4.2

| Protocol | V3.1 overall | V3.6 overall | V4.1 overall | V4.1 single-person | V4.1 two-person |
|---|---:|---:|---:|---:|---:|
| XSet | 66.60% | 66.02% | 69.95% | 67.05% | 80.47% |
| XSub | 66.10% | 68.68% | 70.53% | 67.13% | 82.00% |

V4.2 results are not reported before training. V3.6 and later versions use a stricter group-based validation split, so changes from V3.1 also include a different model-selection procedure.

### 1.3 Confusion Matrix Summary

Strengths:

- Two-person accuracy is clearly higher under both protocols. This is consistent with the explicit interaction and orientation design, although it is not an isolated ablation proof.
- Large or distinctive body motions remain reliable. Examples include `A009` standing up, `A055` hugging, `A097` arm circles, and `A098` arm swings.
- V4.1 improves both the single-person and two-person groups over V3.6.

Limitations:

- Single-person actions are the main accuracy bottleneck. The orientation stream is valid only for two-person frames and therefore does not directly improve single-person hand details.
- Reading, writing, phone/tablet use, OK/victory gestures, stapling, paper folding, and magic-cube actions remain weak because the 25-joint skeleton has limited finger and object information.
- Remaining confusions include writing/typing/phone use, OK/victory gestures, paper operations, and opposite temporal actions such as putting in/taking out.

Detailed outputs:

- [XSet normalized confusion matrix](./outputs_v4.1/Xset/normalized_confusion_matrix.png)
- [XSub normalized confusion matrix](./outputs_v4.1/Xsub/normalized_confusion_matrix.png)
- [XSet group metrics](./outputs_v4.1/Xset/official_test_group_metrics.csv)
- [XSub group metrics](./outputs_v4.1/Xsub/official_test_group_metrics.csv)

---

## 2. Pipeline

```text
Raw NTU .skeleton files
-> missing-sample filtering
-> official bodyID tracking and trackingState confidence
-> official XSub / XSet split
-> unified [T, 2, 25, 3] skeleton tensor
-> joint, bone, interaction, orientation streams
-> confidence-aware token self-attention and pooling
-> four-stream self-attention fusion
-> packed Bi-LSTM -> global temporal attention
-> 33 local semantic relations -> cross-attention -> per-person relation pooling
-> 64-frame sliding windows -> 32 sampled frames -> shared local Bi-LSTM
-> within-window and across-window attention -> gated late fusion
-> 120-class prediction
```

The root for per-person joint and bone normalization is NTU joint 1 (`SpineBase`). Coordinates are root-centered and divided by the average valid bone length. The interaction stream instead keeps person 2 relative to person 1's root.

---

## 3. Feature Design

Each preprocessed sample contains:

| Feature | Shape | Description |
|---|---|---|
| `joint` | `[T, 2, 25, 6]` | normalized xyz + first-order velocity |
| `bone` | `[T, 2, 25, 8]` | vector, length, velocity, adjacent-bone cosine |
| `interaction` | `[T, 51, 8]` | root, matching-joint, and matching-bone relations |
| `orientation` | `[T, 4, 4]` | two facing, inter-person line, relative angle tokens |
| `joint_confidence` | `[T, 2, 25]` | NTU tracking confidence |
| `person_mask` | `[T, 2]` | valid persons |
| `orientation_mask` | `[T, 4]` | valid orientation tokens |

The local branch derives `[T, 2, 33, 8]` relation tokens at runtime from `joint`, `joint_confidence`, and `person_mask`. They are not stored in shards, avoiding about 45% extra floating-point input data.

### 3.1 Joint and Bone Streams

The joint stream uses normalized coordinates and velocity:

```text
[x, y, z, vx, vy, vz]
```

The bone stream uses:

```text
[bone_dx, bone_dy, bone_dz, length, bone_vx, bone_vy, bone_vz, adjacent_cos]
```

### 3.2 Interaction Stream

The 51 interaction tokens are:

```text
1 root-to-root relation
25 matching-joint relations
25 matching-bone relations
```

Each token contains relative xyz, distance, relative velocity, and one extra value. The matching-bone extra value is direction cosine; it is zero for root and joint tokens.

### 3.3 Orientation Stream

The four tokens represent:

```text
person 1 facing relative to person 2
person 2 facing relative to person 1
horizontal inter-person distance and direction change
relative facing angle
```

Facing directions are derived from shoulder, hip, and vertical torso vectors. The inter-person line is projected onto the horizontal body plane. This stream is masked unless both persons and the required geometry are valid.

### 3.4 Confidence and Masks

Joint confidence is used directly. Bone confidence uses the weaker endpoint; cross-person relation confidence uses the weaker person relation; orientation confidence averages its supporting torso joints and uses the weaker value for cross-person tokens.

Confidence scales projected tokens and biases attention pooling with `log(confidence)`. Person, interaction, orientation, frame, and padding masks prevent invalid values from entering attention, standardization, or temporal pooling.

---

## 4. Model

Each frame is encoded as four stream features:

```text
joint_frame
bone_frame
interaction_frame
orientation_frame
```

Joint and bone streams contain 50 tokens per frame. The interaction stream contains 51 tokens and the orientation stream contains 4 token-specific projections. Each stream applies self-attention and confidence-aware pooling.

Four stream tokens are fused by stream-level self-attention. The original stream features and attended feature form the global path:

```text
concat[joint, bone, interaction, orientation, fused]
-> projection
-> packed Bi-LSTM
-> global temporal attention -> [B, 256]
```

The local path runs in parallel:

```text
normalized joint position/velocity
-> 33 semantic relations per person
-> relation-to-joint cross-attention
-> confidence-aware relation pooling per person -> [B, T, 2, 64]
-> 64-frame windows with stride 32 and up to 32 uniformly sampled valid frames
-> shared Bi-LSTM with 32 hidden units per direction
-> within-window attention, person aggregation, and window attention -> [B, 64]
```

The local feature is controlled by a learned 64-dimensional gate. The classifier receives `[global, gated_local, has_interaction]` with shape `[B, 321]`.

With the default 120-class configuration, V4.2 has 535,299 trainable parameters.

The model stores its latest pooling weights in `model.last_attention`.

---

## 5. Data and Validation

Preprocessing is implemented in `data_preprocess.py` and stores variable-length samples in shards:

```text
ntu_preprocessed/<protocol>_v3.6/
  split_meta.pt
  shards/
    shard_00000.pt
    ...
```

Shards store concatenated features, masks, offsets, and labels. Sample setup and subject IDs are stored in `split_meta.pt`. Raw skeletons and body metadata are not duplicated after feature construction.

V4.2 does not require preprocessing again when compatible V3.6 shards already exist.

Validation is selected only from the official training partition:

```text
XSet -> hold out complete setup groups
XSub -> hold out complete subject groups
```

The selection targets the configured validation fraction while retaining class coverage. Standardization statistics are computed only from the resulting training subset.

---

## 6. Training

Run:

```bash
python main.py
```

Main settings:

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

Training uses AdamW, cross-entropy loss, gradient clipping, and `ReduceLROnPlateau` monitored by validation loss. The best checkpoint is selected by validation Top-1, with validation loss as the tie-breaker. Early stopping ends training after six consecutive non-improving epochs.

Every epoch records overall, single-person, and two-person Top-1 for both training and validation. The selected checkpoint is evaluated once on the official test set.

---

## 7. Usage

Edit paths and protocol in `config.py`:

```python
PROTOCOL = "ntu120_xset"  # or "ntu120_xsub"
CONFIG["raw_root"] = "./skeleton_data"
CONFIG["preprocess_save_root"] = "./ntu_preprocessed"
CONFIG["missing_file"] = "./NTU_RGBD120_samples_with_missing_skeletons.txt"
```

Preprocess only when V3.6 shards do not exist, then train:

```bash
python data_preprocess.py
python main.py
```

---

## 8. Main Files

```text
config.py              project configuration
skeleton_io.py         bodyID-based parser, confidence, official split
feature_utils.py       masks, normalization, velocity
joint_feature.py       joint stream
bone_feature.py        bone stream
interaction_feature.py interaction and orientation streams
local_semantic_feature.py vectorized 33-relation token construction
data_preprocess.py     parallel preprocessing and shard saving
dataset.py             shard loading, standardization, length buckets, padding
model.py               global-local dual-path classifier
engine.py              training, grouped metrics, early stopping, evaluation
main.py                entry point and output saving
plots.py               curves, confusion matrix, metric CSV files
```

---

## 9. Outputs

Each protocol output folder contains:

```text
outputs_v4.2/Xset/ or outputs_v4.2/Xsub/
  dual_path_local_semantic_<protocol>.pth
  training_history.png
  action_group_accuracy_history.png
  normalized_confusion_matrix.png
  normalized_confusion_matrix.csv
  official_test_group_metrics.csv
```

The checkpoint includes the model, mappings, configuration, standardization statistics, best validation epoch/metrics, official test overall/single/two-person metrics, confusion counts, history, and two-person action IDs.
