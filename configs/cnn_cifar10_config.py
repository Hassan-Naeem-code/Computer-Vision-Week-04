from dataclasses import dataclass


@dataclass
class CNNCifar10Config:
    """Hyperparameters for CNN on CIFAR-10."""

    # Data
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 2

    # Model
    in_channels: int = 3
    conv1_out_channels: int = 32
    kernel_size: int = 3
    num_classes: int = 10

    # Training
    learning_rate: float = 0.001
    epochs: int = 5
    seed: int = 42

    # Outputs
    output_dir: str = "./outputs/cnn_cifar10"
