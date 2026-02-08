"""Train and evaluate a Fully Connected Neural Network (FCNN) on MNIST."""

import logging

import torch.nn as nn
import torch.optim as optim

from configs.fcnn_mnist_config import FCNNMnistConfig
from models import FCNN
from utils.helpers import set_seed, get_device, setup_logging
from utils.data_loaders import get_mnist_loaders
from utils.trainer import train
from utils.evaluator import evaluate
from utils.visualization import plot_loss_curve, show_sample_image


def main():
    cfg = FCNNMnistConfig()

    # Setup
    setup_logging(cfg.output_dir)
    set_seed(cfg.seed)
    device = get_device()

    logging.info("=== FCNN on MNIST ===")
    logging.info(f"Config: {cfg}")

    # Data
    train_loader, test_loader = get_mnist_loaders(
        data_dir=cfg.data_dir, batch_size=cfg.batch_size, num_workers=cfg.num_workers
    )

    # Save a sample image
    show_sample_image(train_loader.dataset, cfg.output_dir, "sample_mnist.png")

    # Model, loss, optimizer
    model = FCNN(
        input_size=cfg.input_size, hidden_size=cfg.hidden_size, num_classes=cfg.num_classes
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)

    logging.info(f"Model:\n{model}")

    # Train
    epoch_losses = train(model, train_loader, criterion, optimizer, device, cfg.epochs, cfg.output_dir)

    # Evaluate on test set
    results = evaluate(model, test_loader, criterion, device)

    # Visualization
    plot_loss_curve(epoch_losses, cfg.output_dir)

    logging.info(f"Final Test Accuracy: {results['accuracy']:.2f}%")
    logging.info("Done.")


if __name__ == "__main__":
    main()
