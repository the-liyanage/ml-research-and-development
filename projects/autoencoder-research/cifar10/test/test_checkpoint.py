
import torch
import torch.nn as nn

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models.cnn_autoencoder import CNNAutoencoder
from training.checkpoint import save_checkpoint, load_checkpoint


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

checkpoint_path = Path(__file__).resolve().parents[1] / "checkpoints" / "test_checkpoint.pth"

# Create a model and optimizer
model = CNNAutoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Save a checkpoint
save_checkpoint(
    model,
    optimizer,
    epoch=5,
    train_loss=0.025,
    val_loss=0.027,
    checkpoint_path=checkpoint_path
)

# Create a fresh model and optimizer
restored_model = CNNAutoencoder().to(device)
restored_optimizer = torch.optim.Adam(
    restored_model.parameters(),
    lr=0.001
)

# Load checkpoint
start_epoch, checkpoint = load_checkpoint(
    restored_model,
    restored_optimizer,
    checkpoint_path,
    device
)

print("Resume from epoch:", start_epoch)
print("Saved training loss:", checkpoint["train_loss"])
print("Saved validation loss:", checkpoint["val_loss"])

# Verify model parameters
parameters_match = all(
    torch.equal(original, restored)
    for original, restored in zip(
        model.parameters(),
        restored_model.parameters()
    )
)

print("Model parameters restored correctly:", parameters_match)
