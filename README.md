
# YOLO-CCT: Transformer-Enhanced Object Detection

![Python](https://img.shields.io/badge/Python-Programming-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange?logo=pytorch)
![YOLO](https://img.shields.io/badge/YOLO-Object_Detection-purple)
![Transformer](https://img.shields.io/badge/CCT-Transformer-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Kalkidan Debassu  
**University:** University of the District of Columbia  
**Project Completed:** December 2025  
**Domain:** Artificial Intelligence, Deep Learning and Computer Vision

## Project Overview

YOLO-CCT is an experimental object detection architecture that combines a Compact Convolutional Transformer (CCT) backbone with a YOLO-style detection head.

The project investigates whether a lightweight transformer-based architecture can provide functional multi-class object detection while maintaining a small model size and reduced computational requirements.

## Project Objectives

- Implement a Compact Convolutional Transformer backbone.
- Integrate transformer-based feature extraction with YOLO detection.
- Train a multi-class object detection model using PyTorch.
- Evaluate detection performance and CPU inference speed.
- Investigate the trade-off between model complexity and detection accuracy.

## Model Architecture

```mermaid
flowchart TD
    A[Input Image 224 x 224] --> B[Convolutional Tokenizer]
    B --> C[CCT Transformer Encoder]
    C --> D[Spatial Feature Map]
    D --> E[YOLO Detection Head]
    E --> F[Bounding Boxes]
    E --> G[Objectness Scores]
    E --> H[Class Predictions]
```

### Architecture Configuration

| Component | Configuration |
|---|---|
| Backbone | Compact Convolutional Transformer |
| Detection Head | YOLO-style |
| Input Resolution | 224 × 224 |
| Embedding Dimension | 128 |
| Transformer Layers | 2 |
| Attention Heads | 4 |
| Detection Grid | 56 × 56 |
| Anchors per Cell | 3 |
| Object Classes | 20 |

## Dataset

The model was trained using the Pascal VOC 2012 dataset.

A subset of 2,000 images was selected for training due to CPU and memory constraints.

The dataset contains 20 object categories, including people, vehicles, animals, and household objects.

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 25 |
| Batch Size | 2 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Training Device | CPU |
| Training Images | 2,000 |
| Total Training Time | 34.14 hours |

The custom loss function incorporates bounding-box regression, objectness, and classification components.

## Experimental Results

| Metric | Recorded Result |
|---|---:|
| Total Parameters | 1,367,883 |
| Backbone Parameters | 1,029,376 |
| Detection Head Parameters | 338,507 |
| Model Size | 5.22 MB |
| Initial Training Loss | 28.96 |
| Final Training Loss | 4.47 |
| Training Loss Reduction | 84.6% |
| Experimental mAP@50 | 21.88% |
| CPU Forward-Pass Speed | 5.29 FPS |

The results demonstrate a functional lightweight object detection implementation with a compact parameter count.

The experimental mAP is reported from the repository's custom evaluator and is not an official Pascal VOC benchmark.

### Evaluation Limitations

The current evaluation uses the trainval partition, which includes training images. Its custom AP implementation also requires improvements to enforce image-specific prediction matching.

Therefore, the recorded mAP should be treated as a preliminary experimental result rather than independent held-out detection accuracy.

CPU FPS measures model forward-pass throughput and does not include the complete image processing and visualization pipeline.

## Technical Contributions

- Custom transformer-based feature extraction architecture.
- Integration of convolutional tokenization and multi-head self-attention.
- Implementation of a YOLO-style detection head.
- Custom object detection loss function.
- Training checkpoint management and metric logging.
- Multi-class object detection and visualization.
- Experimental inference benchmarking.

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, torchvision |
| Computer Vision | YOLO-style Object Detection |
| Architecture | Compact Convolutional Transformer |
| Data Processing | NumPy, Pillow |
| Dataset | Pascal VOC 2012 |
| Version Control | Git and GitHub |

## Repository Structure

```text
CCT-YOLO-Real-Time-Object-Detection/
├── models/
│   ├── cct_backbone.py
│   ├── yolo_head.py
│   └── yolo_cct.py
├── utils/
│   ├── dataset.py
│   └── loss.py
├── outputs/
│   ├── training_results.json
│   ├── evaluation_results.json
│   ├── yolo_cct_best.pth
│   ├── yolo_cct_final.pth
│   └── test_results/
├── train.py
├── evaluate.py
├── test.py
├── PROJECT_REPORT.md
├── LICENSE
└── README.md
```

## Installation

### Clone the Repository

```bash
git clone https://github.com/kalina0817/CCT-YOLO-Real-Time-Object-Detection.git
cd CCT-YOLO-Real-Time-Object-Detection
```

### Install Dependencies

```bash
pip install "torch>=2.0.0" torchvision pillow numpy
```

### Configure the Dataset

The scripts expect Pascal VOC 2012 at the following relative location:

```text
../voc2012_dataset/VOC2012_train_val/VOC2012_train_val/
```

Update the dataset path in the scripts if the dataset is stored elsewhere.

## Usage

### Train the Model

```bash
python train.py
```

### Evaluate the Model

```bash
python evaluate.py
```

### Run Sample Image Inference

```bash
python test.py
```

Saved checkpoints and evaluation outputs are available in the `outputs/` directory. Git LFS may be required to retrieve large checkpoint files.

## Results and Documentation

- [Training History](outputs/training_results.json)
- [Evaluation Results](outputs/evaluation_results.json)
- [Object Detection Examples](outputs/test_results/)
- [Complete Project Report](PROJECT_REPORT.md)

## Future Improvements

- Train on the complete dataset using GPU acceleration.
- Evaluate on an independent held-out dataset.
- Correct prediction matching in the custom AP evaluator.
- Compare baseline architectures under identical experimental conditions.
- Improve detection accuracy across underperforming object categories.
- Optimize inference for real-time deployment.

## License

This project is licensed under the MIT License.

## Author

**Kalkidan Debassu**

AI Engineer | M.S. in Computer Science

University of the District of Columbia

[GitHub Profile](https://github.com/kalina0817)
