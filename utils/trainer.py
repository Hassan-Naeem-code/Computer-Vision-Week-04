import logging
import os

import torch
import torch.nn as nn

from utils.helpers import ensure_dir


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch, returning average loss."""
    model.train()
    running_loss = 0.0
    num_batches = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / num_batches


def train(model, train_loader, criterion, optimizer, device, epochs, output_dir):
    """Full training loop with logging and model checkpoint saving.

    Returns:
        list[float]: Average loss per epoch.
    """
    ensure_dir(output_dir)
    epoch_losses = []

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        epoch_losses.append(avg_loss)
        logging.info(f"Epoch [{epoch}/{epochs}]  Avg Loss: {avg_loss:.4f}")

    # Save final model checkpoint
    checkpoint_path = os.path.join(output_dir, "model.pth")
    torch.save(model.state_dict(), checkpoint_path)
    logging.info(f"Model saved to {checkpoint_path}")

    return epoch_losses
