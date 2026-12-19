# Two-Person Bi-LSTM Skeleton Action Recognition V4.5

[中文版本](./README.zh-CN.md)

Skeleton-only NTU RGB+D 120 action recognition. V4.5 keeps the V4.1 global-local classifier, sequence-level body coordinates and interaction rotation augmentation, and restores four-fold protocol-group validation.

## 1. V4.5 summary

```text
MODEL_VERSION = "v4.5"
DATA_VERSION = "v4.5"
```

Compared with V4.1:

- Joint, bone, and local-semantic geometry use one confidence-weighted body coordinate system per person sequence.
- Training randomly rotates interaction relation and velocity vectors by yaw and pitch.
- Four protocol-group validation folds select the epoch count and learning-rate schedule.
- A new model is then trained from scratch on the complete official training partition.
- The official test partition is evaluated once after final training.

V4.5 keeps the V4.1 cross-entropy objective and does not contain the V4.3 prototype-contrastive code.

### Reference results

| Protocol | V3.1 | V3.6 | V4.1 | V4.4 single split | V4.5 four-fold |
|---|---:|---:|---:|---:|---:|
| XSet | 66.60% | 66.02% | 69.95% | 70.12% | **71.77%** |
| XSub | 66.10% | 68.68% | 70.53% | 70.08% | **71.56%** |

V4.5 reaches 69.15%/81.28% single-/two-person accuracy on XSet and 68.27%/82.62% on XSub. The XSet selection folds deterministically reproduce the earlier four-fold run; the V4.5 result is reported separately because the complete V4.5 pipeline and identifiers are now consistent.

## 2. Model

```text
joint [B,T,2,25,6] ----------- self-attention -> [B,T,64] --+
bone [B,T,2,25,8] ------------ self-attention -> [B,T,64] --+
interaction [B,T,51,8] ------- self-attention -> [B,T,64] --+-> stream attention -> fused [B,T,64]
orientation [B,T,4,4] -------- self-attention -> [B,T,64] --+

[four stream frames + fused frame] -> concat [B,T,320] -> project [B,T,64]
                                  -> Bi-LSTM -> temporal attention -> [B,256]

joint geometry -> 33 relations/person -> cross-attention
               -> 3/5/9 temporal convolution -> local temporal attention -> [B,64]

[global 256, gated local 64, interaction flag 1] -> classifier -> 120 classes
```

The default model has 532,098 trainable parameters. Official Body ID slots, confidence masks, packed Bi-LSTM sequences, and the V4.1 local semantic path are unchanged.

## 3. Body coordinates

Preprocessing builds sequence-stable body axes and scale for each person:

- Origin: a per-frame confidence-weighted `SpineBase`, `HipLeft`, and `HipRight` center.
- Up axis: pelvis origin to `SpineShoulder`.
- Lateral axis: confidence-weighted shoulder and hip directions.
- Forward axis: cross product of the lateral and up axes.
- Scale: confidence-weighted mean valid bone length.

The same basis and scale are applied to every frame while the origin follows the pelvis. Joint velocity, bone features, and 33 local relations are derived from the canonical geometry. Interaction and orientation retain camera-coordinate directions; the interaction stream is additionally translated to person 1's SpineBase and scaled by the mean valid bone length.

V4.5 uses the same feature schema as V4.4, but the dataset version is checked strictly. Run preprocessing once to generate V4.5 shards.

## 4. Selection and final training

Selection uses four group-disjoint folds inside the official training partition:

- XSet: the 16 official training setups are partitioned into four folds.
- XSub: the 53 official training subjects are partitioned as evenly as possible.
- Candidate partitions are chosen deterministically for sample and class balance.
- Every training setup or subject is used for validation exactly once.

Each fold computes standardization only from its training subset. Validation loss controls the scheduler, and validation Top-1 selects the best epoch.

After selection:

1. The median of the four best epochs becomes the final epoch count.
2. The per-epoch median of the fold learning rates becomes the final schedule.
3. A new model is initialized and trained from scratch on the complete official training partition.
4. Standardization is recomputed from the complete official training partition.
5. The final model is evaluated once on the official test partition.

The final run does not continue any fold model's weights. Cross-validation selects the training procedure; final training uses every official training sample.

## 5. Run

Set `PROTOCOL` in `config.py`:

```python
PROTOCOL = "ntu120_xset"  # or "ntu120_xsub"
MODEL_VERSION = "v4.5"
DATA_VERSION = "v4.5"
```

Generate V4.5 data and train:

```bash
python data_preprocess.py
python main.py
```

Main settings:

```python
"cross_validation_folds": 4,
"fold_search_candidates": 4096,
"interaction_yaw_augmentation_degrees": 30.0,
"interaction_pitch_augmentation_degrees": 15.0,
"num_epochs": 100,
"early_stopping_patience": 6,
```

## 6. Outputs

```text
outputs_v4.5/Xset/ or outputs_v4.5/Xsub/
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

The checkpoint stores all fold histories and group IDs, the final schedule, full-training history, official-test metrics, mappings, configuration, and standardization statistics.

## 7. Main files

```text
skeleton_io.py             NTU parsing, official Body ID and protocol splits
feature_utils.py           V4.5 body coordinates, velocity and normalization
joint_feature.py           joint stream
bone_feature.py            bone stream
interaction_feature.py     interaction and orientation streams
local_semantic_feature.py  33 local semantic relations
data_preprocess.py         parallel preprocessing and V4.5 shards
data_utils.py              protocol-group four-fold validation
dataset.py                 shards, standardization, padding and samplers
model.py                   V4.1 global-local classifier used by V4.5
engine.py                  fold training, full training and evaluation
main.py                    V4.5 orchestration and output saving
plots.py                   curves, confusion matrix and CSV outputs
```
