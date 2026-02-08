import logging

import torch
import torch.nn as nn


def evaluate(model, test_loader, criterion, device):
    """Evaluate model on the test set.

    Returns:
        dict with 'test_loss' and 'accuracy'.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(test_loader)
    accuracy = 100.0 * correct / total

    logging.info(f"Test Loss: {avg_loss:.4f}  |  Accuracy: {accuracy:.2f}%")

    return {"test_loss": avg_loss, "accuracy": accuracy}
