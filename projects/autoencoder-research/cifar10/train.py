
import torch
import torch.nn as nn

from pathlib import Path
import sys
import time

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent / "src")
)

from models.cnn_autoencoder import CNNAutoencoder

from training.dataset import get_cifar10_loaders
from training.engine import train_one_epoch, validate_one_epoch
from training.checkpoint import save_checkpoint, load_checkpoint


# Configuration
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)




# Load datasets
train_loader, val_loader, test_loader = get_cifar10_loaders(
    batch_size=BATCH_SIZE
)

# Initialize model
model = CNNAutoencoder().to(device)

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Checkpoint location
checkpoint_path = (
    Path(__file__).resolve().parent
    / "checkpoints"
    / "cnn_latest.pth"
)



for epoch in range(1, EPOCHS + 1):

    start_time = time.time()

    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device
    )

    val_loss = validate_one_epoch(
        model,
        val_loader,
        criterion,
        device
    )

    # Save checkpoint after each epoch
    save_checkpoint(
        model,
        optimizer,
        epoch,
        train_loss,
        val_loss,
        checkpoint_path
    )

    epoch_time = time.time() - start_time

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f} "
        f"Time: {epoch_time:.2f}s"
    )
