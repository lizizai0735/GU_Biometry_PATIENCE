# 🩺 Multi-Task Ultrasound Keypoint Localization & Semi-Supervised Framework

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active%20Development-orange.svg)]()

A robust, semi-supervised deep learning framework designed for precise anatomical keypoint localization in ultrasound imagery. Powered by foundational Vision Transformers (**DINOv2**) and **Differentiable Spatial to Numerical Transforms (DSNT)**.

</div>

---

## 🌟 Overview

This repository provides an enterprise-grade deep learning solution for automated medical ultrasound biometry and echocardiography analysis. It handles multi-task keypoint regression across diverse clinical anatomical landmarks (e.g., **A4C, AOP, FA, HC, IVC, PLAX, PSAX, fetal_femur, FUGC**). 

By combining supervised heatmap/coordinate supervision with a **Semi-Supervised Mean Teacher** paradigm, the pipeline efficiently leverages massive pools of unlabeled ultrasound data while maintaining strict geometric and spatial fidelity.

---

## 🚀 Key Technical Features

* **Foundational Vision Transformer Backbone**: Leverages `vit_small_patch14_dinov2` for robust, generalized feature extraction from medical images.
* **Semi-Supervised Mean Teacher Paradigm**: Employs an Exponential Moving Average (EMA) teacher model with dynamic confidence thresholding and consistency loss to utilize unlabeled scans.
* **Sub-Pixel Coordinate Precision (DSNT)**: Implements Differentiable Spatial to Numerical Transform (DSNT) with task-specific learnable temperatures to extract continuous, sub-pixel coordinates without quantization errors.
* **Task-Isolated Decoders**: Each task features an individual `HeatmapHead` equipped with Squeeze-and-Excitation (SE) channel attention, bilinear upsampling, and normalized coordinate grid injection to prevent cross-task gradient interference.
* **Automated Data Hygiene**: Built-in split-screen artifact detection dynamically scans and filters out corrupted or dual-view ultrasound exports before model training.
* **Balanced Task Uniform Sampling**: Utilizes a custom `KeypointUniformSampler` to guarantee balanced task-level batching, preventing dominant categories from overshadowing under-represented structures.

---

## 📂 Repository Architecture

```text
├── dataset.py            # Labeled/Unlabeled dataset handlers, CLAHE preprocessing, Gaussian heatmap generation, Uniform Sampler
├── model_factory.py      # Neural network architecture: DINOv2 backbone, HeatmapHead, SEBlock, DSNT, MultiTaskModelFactory
├── train.py              # Main training script: semi-supervised loop, EMA updates, OneCycleLR scheduling, automated checkpointing
├── model.py              # Folder-based inference script: weights loading, coordinate prediction, JSON export
└── utils.py              # Seed initialization, custom collate functions, and Mean Radial Error (MRE) calculation metrics
```

---

## ⚙️ Installation & Requirements

Ensure you have a CUDA-enabled GPU and a modern PyTorch environment configured. Install the dependencies using:

```bash
pip install torch torchvision timm albumentations opencv-python pandas tqdm numpy
```

---

## 💻 Usage Guide

### 1. Training (Semi-Supervised Mode)
The training pipeline automatically splits the dataset, filters split-screen artifacts, and optimizes using AdamW with OneCycleLR scheduling.

```bash
python train.py --val-split 0.2
```

*To resume training from the latest checkpoint:*
```bash
python train.py --resume ./checkpoints_pro1/latest_training_state.pth
```

### 2. Inference & Evaluation
Run the inference script to evaluate multi-modal architectures and generate coordinate predictions on a validation folder structure.

```bash
python model.py \
    --data-root ./val_data \
    --model-path ./checkpoints_pro1/best_model.pth \
    --output-dir ./predictions \
    --batch-size 8
```

---

## 📊 Evaluation Metrics

Model performance is evaluated using **Mean Radial Error (MRE)** measured in pixels. Predictions are dynamically scaled back to original image dimensions, ensuring robust and clinically meaningful evaluation across valid labeled keypoints.
