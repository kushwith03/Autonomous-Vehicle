# Autonomous Vehicle Simulation — End-to-End Driving Pipeline

[![CI Pipeline](https://github.com/kushwith03/Autonomous-Vehicle/actions/workflows/ci.yml/badge.svg)](https://github.com/kushwith03/Autonomous-Vehicle/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CARLA](https://img.shields.io/badge/CARLA-0.9.13+-0B5FFF?style=flat)](https://carla.org/)

An end-to-end autonomous driving simulation pipeline trained on **~8K multimodal image frames** from **Cityscapes** and **CARLA** simulation environments, implementing behavioral cloning with a deep **PyTorch AutoEncoder + CNN architecture** for **sub-50 ms inference latency** on real-time steering, throttle, and brake prediction.

---

## System Architecture

```mermaid
flowchart LR
    Data["Cityscapes & CARLA<br/>(~8K Multimodal Frames)"] --> Aug["Synthetic Augmentation & Normalization<br/>(ColorJitter, GaussianBlur, Channel Norm)"]
    Aug --> AE["PyTorch AutoEncoder<br/>(128x128x3 -> 8,192-D Latent)"]
    Aug --> CNN["CNN Behavioral Cloning<br/>(End-to-End Baseline)"]
    AE --> Ctrl["ControlNet MLP<br/>(Latent -> Control Vector)"]
    Ctrl --> Action["Closed-Loop Vehicle Control<br/>(Steer, Throttle, Brake | <50 ms)"]
```

---

## Key Engineering Highlights

- **Multimodal Training Corpus (~8K Frames):** Unified `CarlaDataset` loader ([data/dataset.py](data/dataset.py)) supporting Cityscapes and CARLA simulation frames with synchronized steering, throttle, and brake telemetry.
- **Decoupled AutoEncoder + CNN Behavioral Cloning:** Convolutional AutoEncoder ([models/autoencoder.py](models/autoencoder.py)) compresses $128 \times 128 \times 3$ RGB frames into an $8{,}192$-D latent vector mapped by `ControlNet` ([models/controller.py](models/controller.py)), alongside a direct `CNNController` ([models/cnn_controller.py](models/cnn_controller.py)).
- **Sub-50 ms Real-Time Inference:** [inference/predictor.py](inference/predictor.py) and [utils/benchmark.py](utils/benchmark.py) track per-frame latency (`mean`, `p50`, `p95`, `p99`) with automated `<50 ms` latency assertions.
- **Adverse Weather & Lighting Robustness:** Synthetic data augmentation (`ColorJitter`, `GaussianBlur`) and ImageNet channel normalization ([data/transforms.py](data/transforms.py)) paired with dynamic CARLA weather simulation ([carla_integration/carla_client.py](carla_integration/carla_client.py)).

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision
- **Simulation:** CARLA Simulator (0.9.13+)
- **Computer Vision:** OpenCV, Pillow
- **Analytics & CI:** NumPy, Pandas, Scikit-learn, TensorBoard, Pytest, GitHub Actions

---

## Project Structure

```text
Autonomous-Vehicle/
├── carla_integration/  # CARLA simulation client, weather & sensor management
├── data/               # CarlaDataset & synthetic weather/lighting transforms
├── models/             # AutoEncoder, ControlNet MLP & CNNController
├── training/           # Stage 1 (AE), Stage 2 (ControlNet) & CNN BC trainers
├── inference/          # Real-time Predictor with per-frame latency tracking
├── configs/            # Centralized YAML hyperparameter config
├── utils/              # Latency benchmarks & navigation error metrics
└── tests/              # Pytest unit tests for models, metrics & transforms
```

---

## Setup & Verification

1. **Install dependencies:**
   ```bash
   git clone https://github.com/kushwith03/Autonomous-Vehicle.git
   cd Autonomous-Vehicle
   pip install -r requirements.txt
   ```

2. **Run unit tests:**
   ```bash
   python -m pytest tests/ -v
   ```

---

## Author

**R Khushwith Kumar** — Software Engineer  
[Portfolio](https://rkhushwith-portfolio.vercel.app) • [GitHub](https://github.com/kushwith03) • [LinkedIn](https://www.linkedin.com/in/kushwith03/) • [LeetCode](https://leetcode.com/u/kushwith_03/)
