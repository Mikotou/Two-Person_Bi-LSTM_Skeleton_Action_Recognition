# SCORIA-BiLSTM

English · [简体中文](./README.zh-CN.md) · [Skeleton downloads and preprocessing](#dataset-and-preprocessing)

**SCORIA-BiLSTM recognises 120 actions from 3D skeletons.** This PyTorch model follows 25 joints per person over time, giving less weight to joints with low tracking confidence. It predicts one action for a clip of one or two people without using RGB frames or depth maps.

In a handshake and a high five, the hands usually meet at different heights. The model looks at hand position and elbow angle alongside the motion of both people.

![Two paths combine whole-body motion and local joint relations to predict one of 120 actions.](./docs/figures/scoria-overview.png)

## Results on NTU RGB+D 120

The model has **532,098 trainable parameters**. XSet tests it on unseen recording setups and XSub on people who did not appear in training.

| Official test results | XSet | XSub |
| --- | ---: | ---: |
| All 120 classes | **71.77%** | **71.56%** |
| Single-person actions (94 classes) | 69.15% | 68.27% |
| Two-person actions (26 classes) | **81.28%** | **82.62%** |
| Test sequences | 59,477 | 50,919 |

Top-1 accuracy measures how often the highest-scoring action matches the label. The model always chooses among all 120 classes. The single-person and two-person rows group predictions by the true action class.

On XSet, the model recognised **412 of 504 handshakes** and **449 of 492 high fives**. It never mistook one of these two actions for the other.

Fine hand gestures were harder. Of 490 victory signs, the model classified 120 correctly and labelled 206 as “OK”.

<details>
<summary>Which actions did the model confuse?</summary>

Read each arrow from the true action to the predicted action. For example, the model mistook a victory sign for “OK” in 42.0% of XSet clips of that sign (blue) and 26.4% of XSub clips (green).

![Nine common errors, including writing mistaken for phone use and putting on a shoe mistaken for taking it off.](./docs/figures/confusion-pairs.png)

</details>

## How the model works

The code uses body IDs to follow people across frames. When more than two IDs appear, it keeps the two seen in the most frames. In the overview, **g** represents global motion, **l** represents local movement and **h** indicates whether two people were ever visible together.

- The **global path** uses four streams to encode joint positions and velocities, bone geometry, relative motion between people and body orientation. Attention combines the streams within each frame. A bidirectional LSTM reads the sequence in both directions, and temporal attention pools the frames into a 256-dimensional vector.
- The **local path** measures 27 joint-pair relationships and 6 joint angles per person. Cross-attention connects these 33 relations to the 25 joints. Temporal convolutions with widths of 3, 5 and 9 frames capture changes at different speeds.
- A **learned gate** uses all three inputs to scale each of the 64 local features. The classifier combines the gated local features, 256 global features and the two-person flag to produce 120 scores.

<details>
<summary>Explore the full architecture and tensor dimensions</summary>

SCORIA-BiLSTM stands for *Skeleton Confidence- and Orientation-aware Relational Interaction Attention BiLSTM*.

![Full architecture with four global streams, relation-to-joint attention, parallel temporal convolutions and gated fusion.](./docs/figures/scoria-architecture.png)

| Stage | Shape or operation |
| --- | --- |
| Inputs per frame | Joints `2 × 25 × 6`, bones `2 × 25 × 8`, interaction `51 × 8`, orientation `4 × 4` |
| Global path | Four 64-dimensional stream vectors plus one fused vector → 320 → 64 per frame → 256 per sequence |
| Local path | 33 relations per person × 8 features → 4-head cross-attention over 25 joints → 64 per sequence |
| Classifier | 256 + 64 + 1 → 321 → 128 → 120 |

The joint and bone streams use a body-centred coordinate system. The interaction and orientation streams retain the relative geometry of the two people. Each of the four orientation tokens has its own projection network. The local path uses body-centred joints before training-set standardisation.

[Editable architecture diagram](./docs/figures/scoria-architecture.drawio) · [Model implementation](./model.py)

</details>

## Code guide

| Task | Files |
| --- | --- |
| Configure a run and read the skeletons | [config.py](./config.py) · [skeleton_io.py](./skeleton_io.py) |
| Construct the four input streams | [feature_utils.py](./feature_utils.py) · [joint_feature.py](./joint_feature.py) · [bone_feature.py](./bone_feature.py) · [interaction_feature.py](./interaction_feature.py) |
| Prepare data, split folds and batch sequences | [data_preprocess.py](./data_preprocess.py) · [data_utils.py](./data_utils.py) · [dataset.py](./dataset.py) |
| Build local relations and combine both paths | [local_semantic_feature.py](./local_semantic_feature.py) · [model.py](./model.py) |
| Train, evaluate and plot results | [main.py](./main.py) · [engine.py](./engine.py) · [plots.py](./plots.py) |

## Quick start

You can build the model and check its size without downloading any data. The repository does not include pretrained weights or the dataset.

Install the dependencies in a Python 3.10 environment.

```bash
python -m pip install torch numpy matplotlib tqdm
```

### Check the model

Run this in a Python session from the repository root.

```python
from main import build_model

model = build_model(num_classes=120, device="cpu")
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

The randomly initialised model should report `532098` trainable parameters.

## Dataset and preprocessing

[NTU RGB+D 120](https://arxiv.org/abs/1905.04757) contains 114,480 recordings of 106 people performing 120 actions across 32 recording setups. This project only needs the `.skeleton` files. Each frame provides 3D positions and tracking states for 25 joints per person.

### Download both skeleton archives

The [dataset authors](https://github.com/shahroudy/NTURGB-D#how-to-download-the-datasets) provide two Google Drive downloads. **Download both parts to reproduce the full benchmark.** Review the [NTU terms of use](https://rose1.ntu.edu.sg/dataset/actionRecognition/) before downloading.

- **Part 1** (about 5.8 GB) · [nturgbd_skeletons_s001_to_s017.zip](https://drive.google.com/file/d/1CUZnBtYwifVXS21yVg62T-vrPVayso5H/view)
- **Part 2** (about 4.5 GB) · [nturgbd_skeletons_s018_to_s032.zip](https://drive.google.com/file/d/1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w/view)

Extract each archive once under `./skeleton_data/`. Subfolders are fine. Keep the original filenames, since they encode the recording setup, camera, subject, repetition and action label. To use a different location, set `raw_root` in [config.py](./config.py).

### Prepare the features

1. Set `PROTOCOL` in [config.py](./config.py) to `"ntu120_xset"` or `"ntu120_xsub"`.
2. Check that `raw_root` contains files from both archives. When rebuilding a cache, allow space for both copies. The script finishes writing the new one before replacing the old one.
3. From the repository root, run the preprocessing script.

```bash
python data_preprocess.py
```

[The preprocessing script](./data_preprocess.py) skips the [535 recordings with missing or incomplete skeletons](./NTU_RGBD120_samples_with_missing_skeletons.txt). For each sequence, it tracks up to two people, converts tracking states to confidence weights and builds the joint, bone, interaction and orientation streams.

Compare the printed `Total samples` and `Train/Test` counts with the reference run. If they differ, check for missing archives, duplicate files and entries in `bad_files.txt`.

| Protocol | Training | Test | Total |
| --- | ---: | ---: | ---: |
| XSet | 54,468 | 59,477 | 113,945 |
| XSub | 63,026 | 50,919 | 113,945 |

<details>
<summary>How the input becomes a training sample</summary>

- `S001C001P001R001A001.skeleton` identifies setup 1, camera 1, subject 1, repetition 1 and action 1. XSet uses even-numbered setups for training and odd-numbered setups for testing. XSub uses the [training subject list](./skeleton_io.py) and holds out the other subjects.
- Tracking states map to confidence weights of 0, 0.5 and 1. The origin follows the pelvis in each frame. The joint and bone streams use the same body axes and scale throughout each person’s sequence. The interaction and orientation streams preserve the geometry between people.
- Under `./ntu_preprocessed/`, each protocol and data version has its own folder. `split_meta.pt` stores labels and split indices. `shards/*.pt` stores features, confidence weights and masks. Check `bad_files.txt` for rejected files. If no samples are usable, preprocessing stops and keeps the previous cache.

</details>

## Train and evaluate

Keep the selected protocol unchanged and run the following command. Set `"preload_shards"` to `False` in `config.py` if memory is limited.

```bash
python main.py
```

To evaluate the other protocol, change `PROTOCOL` and rerun preprocessing and training.

Training uses CUDA when available and otherwise runs on the CPU. The `Xset/` or `Xsub/` folder under `save_dir` receives a checkpoint, training curves, a confusion matrix and test metrics.

<details>
<summary>How training and evaluation were separated</summary>

Within each training split, four folds held out entire recording setups or subjects. Each fold fitted its own standardisation statistics.

The rounded median of the four best epochs set the training length. Each epoch used the median learning rate of the folds still running at that point. Each protocol used a fresh model trained on its complete training split for 37 epochs. The official test split was evaluated once at the end.

</details>

The diagrams and error analysis are adapted from Figures 4.1, 6.1 and 8.6 of the bachelor's thesis *Spatio-temporal data sequence analysis applied to human action recognition in video* (Warsaw University of Technology, 2026).
