# DBSRNet: Dual-Branch Network for No-Reference Super-Resolution Image Quality Assessment


This repository contains the official implementation of "Dual-Branch Network for No-Reference Super-Resolution Image Quality Assessment" as described in our paper.

## Abstract

No-reference super-resolution image quality assessment (SR-IQA) has become a critical technique for optimizing SR algorithms. The key challenge is how to comprehensively learn visual related features of SR images. Existing methods ignore the context information and feature correlation. To tackle this problem, we propose a dual-branch network for no-reference super-resolution image quality assessment (DBSRNet).

Our approach includes:
- **Dual-branch feature extraction module** - combining residual network and receptive field block net to learn multi-scale local features, while stacked vision transformer blocks learn global features
- **Correlation-based feature fusion** - learning and fusing correlations between dual-branch features using a self-attention mechanism structure
- **Adaptive feature pooling** - generating the final predicted score through an adaptive weighting strategy

Experimental results show that DBSRNet significantly outperforms state-of-the-art methods in terms of prediction accuracy on all SR-IQA datasets.

## Framework
![DBSRNet Framework](DBSRNet/framwork.png)

## Installation

Install a compatible PyTorch and torchvision pair for your GPU or CPU. The training and evaluation code was tested with Python 3.11 and timm 1.0.26.

```bash
git clone https://github.com/Yangfan-123-cell/DBSRNet.git
cd DBSRNet/DBSRNet
python -m pip install -r requirements.txt
```

Run the commands below from the directory containing `train.py`.

## Datasets and splits

The paper used CVIU-17 and QADS for training and evaluation, and SISRSet for cross-dataset evaluation. For each within-dataset split, group all super-resolved versions of the same reference image together. Assign 80% of the reference IDs to training and the remainder to testing. Keep the test set separate from model selection.

Supply your own UTF-8 score lists. Each line contains a mean opinion score (MOS) and an image filename relative to the image directory, separated by whitespace. For example,

```text
3.45  img01_2_01.bmp
4.10  img01_2_02.bmp
```

The loader uses the supplied lists as written. It does not infer reference IDs or generate a split. The examples below assume you also reserved validation references from the training set. Replace the example paths with your local paths.

## Training and evaluation

```bash
python train.py --train_dis_structure_path data/images --train_list data/train.txt --val_dis_structure_path data/images --val_list data/val.txt --name qads
python test.py --test_structure_path data/images --test_list data/test.txt --name qads
```

The first training run loads pretrained ResNet-50 and ViT backbones through timm. Keep the backbones frozen and train the downsampling layers, RFB, shared attention projection, and pooling head with AdamW. Defaults are 200 epochs, batch size 8, learning rate 0.0001, weight decay 0.00001, and 224 × 224 crops. For validation and testing, the model averages scores over 20 random crops per image. Use the same `--seed` and `--n_ensemble` to repeat the evaluation.

Training writes `checkpoints/qads/last.pth` every two epochs and at the final epoch. Pass `--checkpoint checkpoints/qads/last.pth` to resume from the next epoch or evaluate a specific checkpoint. When resuming, `--n_epoch` is the total target epoch count. Evaluation restores both backbones from the checkpoint and writes predictions and MOS values to `checkpoints/qads/scores.txt` in score-list order.

Older checkpoints containing only the regressor and downsampling layers cannot restore the original RFB and attention projection. This version rejects incomplete checkpoints. Train a new model to obtain a full checkpoint.

Run the offline regression tests with randomly initialized backbones and synthetic inputs.

```bash
python -m unittest discover -s tests -v
```

## Model Architecture

Our DBSRNet consists of three key modules:

### 1. Feature Extraction
- **Local-feature branch**: Combines ResNet50 (first three blocks) with RFBNet to extract multi-scale local features
- **Global-feature branch**: Uses stacked Vision Transformer blocks to extract global features

### 2. Feature Fusion
- Correlation analysis module based on self-attention mechanism
- Enhances intrinsic correlation between local and global features

### 3. Feature Pooling
- Adaptive weighting strategy for final score prediction

## Results

These values are from the published paper. The corrected training pipeline has not been benchmarked on these splits.

| Method    | CVIU-17 |       |       |       | QADS   |       |       |       |
|-----------|---------|-------|-------|-------|--------|-------|-------|-------|
|           | SROCC   | PLCC  | KROCC | RMSE  | SROCC  | PLCC  | KROCC | RMSE  |
| DBSRNet   | 0.9824  | 0.9845| 0.8867| 0.4206| 0.9835 | 0.9830| 0.8866| 0.4961|
| TADSRNet  | 0.9516  | 0.9585| 0.8120| 0.7966| 0.9720 | 0.9742| 0.8616| 0.6718|
| KDE-SRIQA | 0.9527  | 0.9513| 0.8044| 0.7618| 0.9632 | 0.9661| 0.8472| 0.6249|



## Acknowledgements

This work was supported by National Natural Science Foundation of China (62402074), the Major Special Project for Technological Innovation and Application Development in Chongqing (CSTB2024TIAD-STX0024), the Science and Technology Research Program of Chongqing Municipal Education Commission (KJQN202300632), Chongqing Postdoctoral Special Funding Project (2022CQBSHTB2057).
