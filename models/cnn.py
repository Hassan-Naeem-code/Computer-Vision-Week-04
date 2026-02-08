import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Simple CNN for image classification with dynamic FC size calculation."""

    def __init__(
        self,
        in_channels: int = 3,
        conv1_out_channels: int = 32,
        kernel_size: int = 3,
        num_classes: int = 10,
        input_size: int = 32,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, conv1_out_channels, kernel_size=kernel_size, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Dynamically calculate the flattened feature size after conv + pool
        fc_input_size = conv1_out_channels * (input_size // 2) * (input_size // 2)
        self.fc1 = nn.Linear(fc_input_size, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x
