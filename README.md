
# CCT-YOLO: Transformer-Enhanced Object Detection

### Lightweight Deep Learning Architecture for Multi-Class Object Detection

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Object%20Detection-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

CCT-YOLO is an experimental deep learning architecture that integrates a Compact Convolutional Transformer (CCT) backbone with a YOLO-style object detection head.

The project investigates the feasibility of combining convolutional feature extraction and transformer-based attention within a lightweight object detection architecture.

Implemented using PyTorch and trained on Pascal VOC 2012, the model is evaluated in terms of detection performance, computational requirements, model size, and CPU inference throughput.

## Problem Statement

Object detection systems often require substantial computational resources, particularly when using complex deep learning architectures.

These requirements can limit deployment in environments with restricted processing power and memory.

This project investigates whether a compact transformer-based architecture can support multi-class object detection while maintaining a relatively small parameter count and model size.

## Research Objectives

- Implement a Compact Convolutional Transformer backbone.
- Integrate convolutional tokenization with transformer-based attention.
- Develop a YOLO-style object detection head.
- Train a multi-class detection model using PyTorch.
- Evaluate model performance and CPU inference throughput.
- Investigate the trade-off between architectural complexity and detection accuracy.

## System Architecture

```text
               Input Image (224 x 224)
                          |
               Convolutional Tokenizer
                          |
               CCT Transformer Encoder
              (Multi-Head Self-Attention)
                          |
                  Spatial Feature Map
                          |
                 YOLO Detection Head
                          |
        +-----------------+-----------------+
        |                 |                 |
  Bounding Boxes    Objectness Scores   Class Predictions
        |                 |                 |
        +-----------------+-----------------+
                          |
                 Object Detection Output
```

The architecture combines convolutional tokenization, transformer-based feature representation, and spatial object prediction.

## Model Architecture Configuration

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

The model was trained using the Pascal VOC 2012 dataset, which contains annotated images across 20 object categories.

| Dataset Attribute | Configuration |
|---|---|
| Dataset | Pascal VOC 2012 |
| Number of Object Classes | 20 |
| Training Subset | 2,000 images |
| Input Resolution | 224 × 224 |
| Task | Multi-class object detection |

A reduced training subset was selected due to CPU and memory constraints.

## Research Methodology

### 1. Convolutional Tokenization

Input images are processed through convolutional layers to generate feature representations suitable for transformer-based processing.

### 2. Transformer-Based Feature Extraction

The Compact Convolutional Transformer encoder uses multi-head self-attention to capture contextual relationships within image features.

### 3. Object Detection

The YOLO-style detection head processes spatial feature maps to predict:

- Object bounding boxes.
- Objectness scores.
- Object class predictions.

### 4. Loss Optimization

A custom object detection loss function incorporates three training components:

- Bounding-box regression loss.
- Objectness loss.
- Classification loss.

### 5. Performance Evaluation

The model is evaluated using experimental detection metrics, model complexity, training loss, and CPU forward-pass throughput.

## Training Configuration

| Training Parameter | Value |
|---|---|
| Epochs | 25 |
| Batch Size | 2 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Training Device | CPU |
| Training Images | 2,000 |
| Total Training Time | 34.14 hours |

## Experimental Results

### Model Complexity

| Metric | Recorded Result |
|---|---:|
| Total Parameters | 1,367,883 |
| Backbone Parameters | 1,029,376 |
| Detection Head Parameters | 338,507 |
| Model Size | 5.22 MB |

### Training Performance

| Metric | Recorded Result |
|---|---:|
| Initial Training Loss | 28.96 |
| Final Training Loss | 4.47 |
| Training Loss Reduction | 84.6% |
| Total Training Time | 34.14 hours |

### Detection and Inference Performance

| Evaluation Metric | Recorded Result |
|---|---:|
| Experimental mAP@50 | 21.88% |
| CPU Forward-Pass Throughput | 5.29 FPS |

### Results Interpretation

The experimental results establish the feasibility of implementing a compact transformer-enhanced object detection architecture with approximately 1.37 million parameters and a model size of 5.22 MB.

The recorded training loss decreased by approximately 84.6% during training.

However, the experimental mAP@50 represents a preliminary result obtained using the project's custom evaluation implementation. It should not be interpreted as an official Pascal VOC benchmark or independent held-out detection accuracy.

The reported CPU throughput measures model forward-pass performance rather than complete end-to-end inference.

## Technical Contributions

- Implemented a custom Compact Convolutional Transformer backbone.
- Integrated convolutional tokenization and multi-head self-attention.
- Developed a YOLO-style object detection head.
- Implemented a custom object detection loss function.
- Developed training, evaluation, and inference workflows.
- Implemented model checkpoint management and metric logging.
- Evaluated model complexity and CPU inference performance.
- Investigated lightweight transformer-based object detection.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, torchvision |
| Computer Vision | YOLO-style Object Detection |
| Feature Extraction | Compact Convolutional Transformer |
| Attention Mechanism | Multi-Head Self-Attention |
| Data Processing | NumPy, Pillow |
| Dataset | Pascal VOC 2012 |
| Version Control | Git, GitHub |

## Repository Structure

```text
CCT-YOLO-Real-Time-Object-Detection/
├── models/
│   ├── cct_backbone.py
│   ├── yolo_head.py
│   └── yolo_cct.py
│
├── utils/
│   ├── dataset.py
│   └── loss.py
│
├── outputs/
│   ├── training_results.json
│   ├── evaluation_results.json
│   ├── yolo_cct_best.pth
│   ├── yolo_cct_final.pth
│   └── test_results/
│
├── check_checkpoint.py
├── check_status.py
├── train.py
├── evaluate.py
├── test.py
├── PROJECT_REPORT.md
├── README.md
├── LICENSE
└── .gitignore
```

## Installation and Reproduction

### 1. Clone the Repository

```bash
git clone https://github.com/kalina0817/CCT-YOLO-Real-Time-Object-Detection.git
cd CCT-YOLO-Real-Time-Object-Detection
```

### 2. Install Dependencies

```bash
pip install "torch>=2.0.0" torchvision pillow numpy
```

### 3. Configure the Dataset

Download and extract the Pascal VOC 2012 dataset.

The current implementation expects the dataset at the following relative location:

```text
../voc2012_dataset/VOC2012_train_val/VOC2012_train_val/
```

Update the dataset path in the relevant scripts if the dataset is stored elsewhere.

## Usage

### Train the Model

```bash
python train.py
```

### Evaluate the Model

```bash
python evaluate.py
```

### Run Object Detection

```bash
python test.py
```

Saved model checkpoints and experimental outputs are available in the `outputs/` directory.

Git LFS may be required to retrieve checkpoint files.

## Results and Documentation

- [Training History](outputs/training_results.json)
- [Evaluation Results](outputs/evaluation_results.json)
- [Object Detection Examples](outputs/test_results/)
- [Complete Project Report](PROJECT_REPORT.md)

## Research Limitations

| Dimension | Limitation |
|---|---|
| Dataset Coverage | Training was conducted using a reduced subset of 2,000 images. |
| Computational Resources | Model training was performed on CPU. |
| Evaluation Independence | The evaluated trainval partition includes training images. |
| Evaluation Methodology | The custom AP implementation requires improved image-specific prediction matching. |
| Baseline Comparison | Comparative evaluation against independent baseline architectures remains future work. |
| Inference Benchmarking | The reported FPS excludes preprocessing, postprocessing, and visualization. |

The current implementation is a lightweight experimental object detection prototype. Reliable real-time deployment and independently validated detection performance have not yet been established.

## Future Research Directions

- Train the architecture on the complete dataset using GPU acceleration.
- Evaluate performance on an independent held-out dataset.
- Improve prediction matching in the custom AP evaluator.
- Compare transformer-enhanced and conventional detection architectures under identical experimental conditions.
- Improve detection accuracy across underperforming object categories.
- Investigate model optimization and quantization.
- Benchmark complete end-to-end inference performance.
- Explore deployment on resource-constrained devices.

## Research Areas

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Object Detection
- Vision Transformers
- Lightweight Neural Networks
- Computationally Efficient AI

## License

This project is distributed under the [MIT License](LICENSE).

## Author

**Kalkidan Debassu**

M.S. in Computer Science  
University of the District of Columbia

[GitHub](https://github.com/kalina0817) | [LinkedIn](https://www.linkedin.com/in/kalkidandebassu/)

