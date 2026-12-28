
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision.utils import make_grid, save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from training.dataset import get_cifar10_loaders
from models.cnn_autoencoder import CNNAutoencoder


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

_, _, test_loader = get_cifar10_loaders()

model = CNNAutoencoder().to(device)

checkpoint_path = (
    PROJECT_ROOT / "checkpoints" / "cnn_cifar10_latest.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

criterion = nn.MSELoss()

running_loss = 0.0
sample_images = None
sample_reconstructions = None

with torch.no_grad():

    for images, _ in test_loader:

        images = images.to(device)

        reconstructed = model(images)

        loss = criterion(reconstructed, images)

        running_loss += loss.item() * images.size(0)

        if sample_images is None:
            sample_images = images[:8].cpu()
            sample_reconstructions = reconstructed[:8].cpu()


test_loss = running_loss / len(test_loader.dataset)

parameters = sum(
    p.numel() for p in model.parameters()
)

comparison = torch.cat(
    [sample_images, sample_reconstructions],
    dim=0
)

grid = make_grid(comparison, nrow=8)

results_dir = PROJECT_ROOT / "results"
results_dir.mkdir(parents=True, exist_ok=True)

save_image(
    grid,
    results_dir / "cnn_cifar10_reconstructions.png"
)

print("CNN Autoencoder Evaluation")
print("--------------------------")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Test samples:", len(test_loader.dataset))
print(f"Test MSE: {test_loss:.6f}")
print("Parameters:", f"{parameters:,}")
print("Reconstruction image saved.")

