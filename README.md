# Assignment 04 — Neural Networks with PyTorch

This assignment explores PyTorch fundamentals through three progressively complex tasks:
autograd exploration, a fully connected network on MNIST, and a CNN on CIFAR-10.

## Project Structure

```
Code/
├── run_autograd.py              # Entry point: autograd demo
├── run_fcnn_mnist.py            # Entry point: FCNN on MNIST
├── run_cnn_cifar10.py           # Entry point: CNN on CIFAR-10
├── configs/
│   ├── fcnn_mnist_config.py     # Hyperparameters for FCNN
│   └── cnn_cifar10_config.py    # Hyperparameters for CNN
├── models/
│   ├── fcnn.py                  # Fully Connected Neural Network
│   └── cnn.py                   # Simple CNN
├── utils/
│   ├── data_loaders.py          # MNIST & CIFAR-10 data loaders
│   ├── trainer.py               # Generic training loop
│   ├── evaluator.py             # Test-set evaluation with accuracy
│   ├── visualization.py         # Loss curves & sample images
│   └── helpers.py               # Seed, device, logging utilities
├── requirements.txt
├── outputs/                     # Generated at runtime (gitignored)
└── data/                        # Datasets downloaded at runtime (gitignored)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run each script from the `Code/` directory:

```bash
# 1. Autograd exploration
python run_autograd.py

# 2. Train & evaluate FCNN on MNIST
python run_fcnn_mnist.py

# 3. Train & evaluate CNN on CIFAR-10
python run_cnn_cifar10.py
```

Outputs (loss curves, sample images, model checkpoints, logs) are saved to `outputs/`.

## Models

| Script              | Model     | Dataset  | Architecture                        | Epochs |
|---------------------|-----------|----------|-------------------------------------|--------|
| `run_fcnn_mnist.py` | FCNN      | MNIST    | 784 → 128 → 10                     | 5      |
| `run_cnn_cifar10.py`| SimpleCNN | CIFAR-10 | Conv2d(3,32,3) → MaxPool → FC → 10 | 5      |

## Key Design Decisions

- **Device auto-detection**: CUDA > MPS (Apple Silicon) > CPU
- **Reproducibility**: Seeds set for `torch`, `numpy`, and `random`
- **Evaluation**: Test-set accuracy reported after training (not just training loss)
- **Config dataclasses**: All hyperparameters centralized and easy to modify
- **CIFAR-10 normalization fix**: Uses `(0.5, 0.5, 0.5)` for all 3 channels (original code used `(0.5,)`)
