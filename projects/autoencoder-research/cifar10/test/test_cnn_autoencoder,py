import torch
import sys

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(project_root / "src")
)

from models.cnn_autoencoder import CNNAutoencoder


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = CNNAutoencoder().to(device)

# Simulate one batch of CIFAR-10 images
images = torch.rand(64, 3, 32, 32).to(device)

# Forward pass
with torch.no_grad():
    output = model(images)

print("Input shape:", images.shape)
print("Output shape:", output.shape)

print("Output minimum:", output.min().item())
print("Output maximum:", output.max().item())

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)