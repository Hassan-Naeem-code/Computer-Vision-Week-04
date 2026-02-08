from dataclasses import dataclass


@dataclass
class FCNNMnistConfig:
    """Hyperparameters for FCNN on MNIST."""

    # Data
    data_dir: str = "./data"
    batch_size: int = 32
    num_workers: int = 2

    # Model
    input_size: int = 28 * 28
    hidden_size: int = 128
    num_classes: int = 10

    # Training
    learning_rate: float = 0.001
    epochs: int = 5
    seed: int = 42

    # Outputs
    output_dir: str = "./outputs/fcnn_mnist"
