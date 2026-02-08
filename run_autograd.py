"""Autograd Exploration — demonstrates PyTorch's automatic differentiation.

Given z = x^2 + y^3, this script computes dz/dx and dz/dy at (x=2, y=3)
using PyTorch's autograd engine.

Expected output:
    dz/dx = 2*x  = 4.0
    dz/dy = 3*y^2 = 27.0
"""

import torch


def main():
    # Define tensors with requires_grad=True to track computation
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)

    # Define an operation: z = x^2 + y^3
    z = x ** 2 + y ** 3

    # Compute gradients via backpropagation
    z.backward()

    # Print gradients
    print(f"z = x^2 + y^3  where x={x.item()}, y={y.item()}")
    print(f"z = {z.item()}")
    print(f"dz/dx = 2*x = {x.grad.item()}")   # Expected: 4.0
    print(f"dz/dy = 3*y^2 = {y.grad.item()}")  # Expected: 27.0


if __name__ == "__main__":
    main()
