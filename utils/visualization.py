import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt

from utils.helpers import ensure_dir


def plot_loss_curve(epoch_losses, output_dir, filename="loss_curve.png"):
    """Plot and save the training loss curve."""
    ensure_dir(output_dir)
    plt.figure()
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.tight_layout()

    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path)
    plt.close()


def show_sample_image(dataset, output_dir, filename="sample.png", index=58):
    """Save a sample image from a dataset."""
    ensure_dir(output_dir)
    image, label = dataset[index]

    plt.figure()
    if image.shape[0] == 1:
        plt.imshow(image.squeeze(), cmap="gray")
    else:
        # Undo normalization for display: image * 0.5 + 0.5
        image = image * 0.5 + 0.5
        plt.imshow(image.permute(1, 2, 0))
    plt.title(f"Sample Image — Label: {label}")
    plt.axis("off")
    plt.tight_layout()

    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path)
    plt.close()
