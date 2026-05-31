# NTU RGB+D 120 Skeleton Action Recognition

[中文版本](./README.zh-CN.md)

This project implements a skeleton-based action recognition pipeline for the **NTU RGB+D 120** dataset.
It reads raw `.skeleton` files, builds three feature streams, trains a self-attention + Bi-LSTM classifier, and evaluates the model with Top-1 accuracy.

The code only uses 3D joint coordinates:

```text
x, y, z
```

It does not use RGB images, depth maps, optical flow, joint orientation, or raw body metadata.

Current Top-1 accuracy: ```66.6%(Xset)``` and ```66.1%(Xsub)```

---

## 1. Project Overview

The project supports both one-person and two-person samples. Each raw skeleton sequence is converted into a unified two-person tensor:

```text
raw_x: [T, 2, 25, 3]
```

where:

```text
T  = number of frames
2  = maximum number of persons
25 = number of NTU skeleton joints
3  = xyz coordinates
```

The main model class is:

```text
ThreeStreamsSelfAttention_BiLSTM_Classifier
```

The current data version is:

```text
DATA_VERSION = "v3.1"
```

The overall workflow is:

```text
Raw NTU .skeleton files
-> missing-sample filtering
-> official XSub / XSet split
-> unified two-person xyz tensor
-> joint, bone, and interaction feature streams
-> person and interaction masks
-> large-block shard storage
-> train-only standardization
-> variable-length batch padding
-> token self-attention
-> stream self-attention fusion
-> packed Bi-LSTM temporal modeling
-> temporal attention pooling
-> action classification
```

---

## 2. Feature Design

Each preprocessed sample contains:

```text
joint:            [T, 2, 25, 6]
bone:             [T, 2, 25, 8]
interaction:      [T, 51, 8]
person_mask:      [T, 2]
interaction_mask: [T]
```

### 2.1 Joint Stream

File:

```text
joint_feature.py
```

The joint stream uses normalized joint coordinates and first-order velocity.

Input:

```text
raw_x:       [T, 2, 25, 3]
person_mask: [T, 2]
```

Processing:

```text
1. Normalize each person separately.
2. Subtract the root joint from all joints.
3. Scale coordinates by average valid bone length.
4. Compute first-order velocity.
5. Concatenate normalized xyz and velocity.
6. Set invalid person frames to zero.
```

Output:

```text
joint: [T, 2, 25, 6]
```

Feature channels:

```text
[x, y, z, vx, vy, vz]
```

### 2.2 Bone Stream

File:

```text
bone_feature.py
```

The bone stream is built from the normalized joint coordinates.

Processing:

```text
1. Build 25 NTU bone slots.
2. Compute each bone vector as joint - parent_joint.
3. Compute bone length.
4. Compute first-order bone velocity.
5. Compute adjacent-bone cosine.
6. Concatenate all bone features.
7. Set invalid person frames to zero.
```

Output:

```text
bone: [T, 2, 25, 8]
```

Feature channels:

```text
[bone_dx, bone_dy, bone_dz, bone_length, bone_vx, bone_vy, bone_vz, adjacent_cos]
```

### 2.3 Interaction Stream

File:

```text
interaction_feature.py
```

The interaction stream describes two-person relations. It is valid only when both persons exist in the same frame.

The stream contains 51 relation tokens:

```text
1  root-to-root relation token
25 matching-joint relation tokens
25 matching-bone relation tokens
```

Processing:

```text
1. Normalize both persons with one shared bone scale.
2. Use person 1 root as the coordinate reference.
3. Compute person-2 minus person-1 joint relations.
4. Compute person-2 minus person-1 bone relations.
5. Add distance, velocity, and extra relation values.
6. Set invalid interaction frames to zero.
```

Output:

```text
interaction: [T, 51, 8]
```

Feature channels:

```text
[rel_x, rel_y, rel_z, distance, rel_vx, rel_vy, rel_vz, extra]
```

For matching-bone tokens, `extra` is the cosine similarity between the two matching bone directions. For root and joint tokens, `extra` is zero.

---

## 3. Mask Design

The code uses masks to separate real data from missing persons, invalid interactions, and padded frames.

### 3.1 Person Mask

File:

```text
feature_utils.py
```

Shape:

```text
person_mask: [T, 2]
```

Definition:

```text
person_mask[t, p] = True  if person p has non-zero joint coordinates in frame t
person_mask[t, p] = False otherwise
```

Used for:

```text
joint and bone feature masking
joint and bone velocity computation
standardization statistics
post-standardization zero masking
joint and bone token masks in the model
```

### 3.2 Interaction Mask

Shape:

```text
interaction_mask: [T]
```

Definition:

```text
interaction_mask[t] = person_mask[t, 0] and person_mask[t, 1]
```

Used for:

```text
interaction feature masking
interaction velocity computation
interaction token masks
stream-level interaction masking
has_interaction flag construction
```

### 3.3 Frame Mask

The frame mask is created inside the model from sequence lengths after batch padding.

Shape:

```text
frame_mask: [B, T_max]
```

Definition:

```text
frame_mask[b, t] = True  if t < lengths[b]
frame_mask[b, t] = False if t is padding
```

Used for:

```text
token masks
stream masks
packed Bi-LSTM input
temporal attention pooling
padding-frame exclusion
```

---

## 4. Data Storage and Loading

Preprocessing is implemented in:

```text
data_preprocess.py
```

Run:

```bash
python data_preprocess.py
```

The output folder is:

```text
./ntu_preprocessed/<protocol>_<DATA_VERSION>/
```

Example:

```text
./ntu_preprocessed/ntu120_xset_v3.1/
```

Stored files:

```text
split_meta.pt
shards/
  shard_00000.pt
  shard_00001.pt
  ...
```

The project uses large-block shard storage. Each shard concatenates multiple variable-length samples along the time dimension and stores offsets and lengths for indexing.

Main shard fields:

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

The dataset code in `dataset.py` reads a sample by `index_map`, `offsets`, and `lengths`.

Standardization is computed from the actual training subset only. Invalid person tokens and invalid interaction frames are excluded. After standardization, masks are applied again so invalid features remain zero.

Batch padding produces:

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

## 5. Model Algorithm

The model is implemented in:

```text
model.py
```

Input:

```text
joint:       [B, T, 2, 25, 6]
bone:        [B, T, 2, 25, 8]
interaction: [B, T, 51, 8]
```

### 5.1 Token Self-Attention

Joint and bone streams are reshaped into 50 tokens per frame:

```text
2 persons * 25 joints = 50 tokens
```

The interaction stream already has 51 relation tokens.

Each stream uses:

```text
linear projection
token identity embeddings
multi-head self-attention
masked attention pooling
```

Token identity embeddings include:

```text
absolute token embedding
local joint / bone / relation id embedding
person embedding for joint and bone tokens
relation type embedding for interaction tokens
```

### 5.2 Stream Self-Attention Fusion

For each frame, the model builds three stream tokens:

```text
joint_frame
bone_frame
interaction_frame
```

The stream fusion module applies self-attention across these three streams. The interaction stream is masked out when the frame is not a valid two-person frame.

### 5.3 Temporal Modeling

The model keeps both stream-specific features and the fused stream feature:

```text
concat[joint_frame, bone_frame, interaction_frame, fused_frame]
```

Then it applies:

```text
linear projection
packed Bi-LSTM
temporal attention pooling
```

Packed sequences allow the Bi-LSTM to ignore padded frames.

### 5.4 Classification

The final temporal feature is concatenated with one binary flag:

```text
has_interaction
```

This flag tells the classifier whether the sample contains at least one valid two-person interaction frame.

Output:

```text
logits: [B, 120]
```

The latest attention weights are stored in:

```python
model.last_attention
```

---

## 6. Training Strategy

Training entry point:

```bash
python main.py
```

Training process:

```text
1. Load preprocessed metadata from split_meta.pt.
2. Optionally preload all shard blocks.
3. Split official training samples into train and validation subsets by class.
4. Compute train-only standardization statistics.
5. Build train, validation, and official test dataloaders.
6. Train with cross-entropy loss.
7. Update parameters with AdamW.
8. Apply gradient clipping with max_norm = 5.0.
9. Use ReduceLROnPlateau for learning-rate scheduling.
10. Select the best model by validation Top-1 accuracy.
11. Use validation loss as the tie-breaker.
12. Evaluate the selected model once on the official test set.
13. Save checkpoint and training curve.
```

Main configuration:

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

## 7. Usage

Edit paths and protocol in `config.py`:

```python
PROTOCOL = "ntu120_xset"  # or "ntu120_xsub"
CONFIG["raw_root"] = "./skeleton data"
CONFIG["preprocess_save_root"] = "./ntu_preprocessed"
CONFIG["missing_file"] = "./NTU_RGBD120_samples_with_missing_skeletons.txt"
```

Preprocess:

```bash
python data_preprocess.py
```

Train and evaluate:

```bash
python main.py
```

Check outputs:

```text
outputs_v3.1/Xset/
outputs_v3.1/Xsub/
```

Main checkpoint:

```text
two_person_bilstm_<protocol>.pth
```

---

## 8. Main Files

```text
config.py              project configuration
skeleton_io.py         .skeleton parser, official split, label mapping
feature_utils.py       masks, normalization, velocity
joint_feature.py       joint stream construction
bone_feature.py        bone stream construction
interaction_feature.py interaction stream construction
data_preprocess.py     preprocessing and shard saving
dataset.py             dataset loading, standardization, padding
model.py               three-stream self-attention + Bi-LSTM classifier
engine.py              training, validation, and test loops
main.py                training entry point
plots.py               training curve plotting
```

---

## 9. Output Files

After preprocessing:

```text
ntu_preprocessed/<protocol>_v3.1/
  split_meta.pt
  shards/
    shard_00000.pt
    shard_00001.pt
    ...
```

After training:

```text
outputs_v3.1/Xset/
outputs_v3.1/Xsub/
```

Saved checkpoint fields:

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
