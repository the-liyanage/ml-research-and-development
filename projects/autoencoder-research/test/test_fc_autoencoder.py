import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
src_path = project_root / "src"

sys.path.insert(0, str(src_path))

import torch 
from models.fc_autoencoder import FCAutoencoder

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = FCAutoencoder().to(device)

# simulate a batch of 64 MNIST images
dummy_images = torch.randn(64, 1, 28, 28).to(device)

# forward pass
reconstructed = model(dummy_images)


print("Input shape:", dummy_images.shape)
print("Output shape:", reconstructed.shape)

print("Model device:", device)

print("Number of parameters:",
      sum(p.numel() for p in model.parameters()))

print("Output mininum:", reconstructed.min().item())
print("Output maximum:", reconstructed.max().item())