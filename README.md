# Two-Person Bi-LSTM Skeleton Action Recognition

This project implements a skeleton-based action recognition pipeline based on the NTU RGB+D 120 dataset.  
The main goal is to classify human actions from 3D skeleton sequences using a two-person Bi-LSTM model with joint and bone features.

The project supports both single-person and two-person action samples by converting every skeleton sequence into a unified two-person representation.

---

## 1. Current project version (V2.2) Overview

The project processes raw NTU `.skeleton` files, extracts normalized skeleton features, builds PyTorch datasets, trains a two-stream Bi-LSTM classifier, and evaluates the model using Top-1 accuracy.

Current TOP-1 acc is: `60.09%(Xsub)` and `61.27%(Xset)`

The overall workflow is:

```text
Raw NTU skeleton files
→ Missing sample filtering
→ Official train/test split
→ Unified two-person skeleton representation
→ Root-centered normalization
→ Bone-scale normalization
→ Joint and bone feature extraction
→ PyTorch dataset construction
→ Two-person Bi-LSTM encoding
→ Feature fusion
→ Action classification
```

---

## 2. Core Algorithms Used in the Project (V2.2)

2.1: Unified Two-Person Representation (`data_preprocess.py`)

```text
Whether a sample contains one or two persons, it is unified into [T, 2, 25, 3].
For single-person samples, the second person is zero-filled so that all inputs share the same shape.
```

2.2: Root-Centered Normalization (`data_preprocess.py`)

```text
Each person’s skeleton sequence subtracts the coordinates of joint 1, making the model focus more on relative body posture.
This reduces the influence of global position changes in the scene.
```

2.3: Bone-Scale Normalization (`data_preprocess.py`)

```text
The code computes the average bone length over valid frames and uses it to scale the coordinates.
This reduces feature-scale differences caused by body size, height, or camera distance.
```

2.4: Joint-Bone Feature Fusion (`data_preprocess.py`)

```text
The joint feature and bone feature are concatenated to form a 150-dimensional feature vector for each person in each frame.
The final preprocessed feature shape becomes [T, 2, 150].
```

2.5: Variable-Length Sequence Padding (`dataset.py`)

```text
Different action samples may contain different numbers of frames.
The collate function pads sequences in the same batch to the same temporal length while preserving the original sequence lengths.
```

2.6: Packed Sequence LSTM (`model.py`)

```text
The model uses packed sequences to process variable-length skeleton data.
This allows the LSTM to ignore padded frames and focus only on valid action frames.
```

2.7: Bi-LSTM Temporal Modeling (`model.py`)

```text
A Bidirectional LSTM is used to model temporal dependencies in skeleton sequences.
The forward LSTM captures information from the beginning to the end of the action, while the backward LSTM captures information from the end to the beginning.
```

2.8: Two-Person Bi-LSTM Encoding (`model.py`)

```text
The input feature is separated into person 1 and person 2 streams.
Each person’s temporal skeleton feature is encoded by a Bi-LSTM encoder to obtain a compact action representation.
```

2.9: Shared Person Stream Design (`model.py`, `config.py`)

```text
When shared person streams are enabled, person 1 and person 2 use the same Bi-LSTM encoder parameters.
This reduces the number of model parameters and forces both persons to be represented by the same temporal encoding strategy.
```

2.10: Two-Person Feature Fusion (`model.py`)

```text
The model fuses the encoded features of two persons using [h1, h2, |h1 - h2|, h1 * h2].
This fusion strategy preserves individual person features while explicitly modeling feature difference and element-wise interaction.
```

2.11: MLP Classifier (`model.py`)

```text
The fused two-person feature is passed into a multilayer perceptron classifier.
The classifier maps the fused representation to the final action class logits.
```

2.12: Cross-Entropy Loss (`engine.py`)

```text
The project uses cross-entropy loss for multi-class action classification.
The model outputs raw logits, and the softmax operation is handled internally by the loss function.
```

2.13: AdamW Optimizer (`engine.py`, `config.py`)

```text
The model is trained using the AdamW optimizer.
AdamW improves the weight decay mechanism of Adam and is commonly used for deep learning model training.
```

2.14: Gradient Clipping (`engine.py`)

```text
Gradient clipping is applied during training to limit the maximum gradient norm.
This helps stabilize LSTM training and reduces the risk of gradient explosion.
```

2.15: Learning Rate Scheduler (`engine.py`, `config.py`)

```text
The project uses ReduceLROnPlateau to adjust the learning rate according to validation loss.
When the validation loss stops improving for several epochs, the learning rate is reduced to make later training more stable.
```


---

## 3. Main Files in the Project

3.1: `config.py`

```text
Stores the main configuration of the project.
It includes dataset paths, model hyperparameters, training parameters, learning rate scheduler settings, validation split settings, and output paths.
```

3.2: `data_preprocess.py`

```text
Converts raw NTU skeleton files into preprocessed PyTorch data.
It performs missing sample filtering, official split assignment, skeleton normalization, joint-bone feature extraction, and dataset saving.
```

3.3: `data_utils.py`

```text
Provides utility functions for training and data preparation.
It includes random seed setting, safe PyTorch loading, metadata loading, stratified train-validation splitting, and DataLoader worker initialization.
```

3.4: `dataset.py`

```text
Defines the PyTorch dataset and dataloader logic.
It loads preprocessed skeleton features, returns sequence data and labels, and pads variable-length sequences within each batch.
```

3.5: `model.py`

```text
Defines the core two-person Bi-LSTM action recognition model.
It includes the single-person Bi-LSTM encoder and the full two-person classifier with feature fusion.
```

3.6: `engine.py`

```text
Implements the training, validation, and testing process.
It handles loss computation, backpropagation, optimizer updates, gradient clipping, learning rate scheduling, accuracy calculation, best model saving, and final evaluation.
```

3.7: `main.py`

```text
This file is the main entry point of the training pipeline.
It loads the configuration, prepares datasets and dataloaders, builds the model, starts training, evaluates the final model, and saves the results.
```

---

## 4. Model Architecture

The model architecture can be summarized as:

```text
Input feature: [B, T, 2, 150]

Person 1 feature: [B, T, 150]
Person 2 feature: [B, T, 150]

Person 1 Bi-LSTM Encoder → h1
Person 2 Bi-LSTM Encoder → h2

Feature fusion:
[h1, h2, |h1 - h2|, h1 * h2]

MLP Classifier

Output:
[B, num_classes]
```

where:

```text
B: batch size
T: number of frames
2: maximum number of persons
150: joint-bone feature dimension for each person
num_classes: number of action classes
```

---

## 5. Training Strategy

The training process includes:

```text
1. Load preprocessed skeleton features base on Xset or Xsub.
2. Split the official training set into training and validation subsets.
3. Build train, validation, and test dataloaders.
4. Train the model with cross-entropy loss.
5. Update model parameters using AdamW.
6. Apply gradient clipping to stabilize LSTM training.
7. Adjust the learning rate using ReduceLROnPlateau based on validation loss.
8. Select the best model according to validation Top-1 accuracy, with validation loss as a tie-breaker.
9. Evaluate the best model once on the official test set.
```
