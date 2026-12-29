
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from training.dataset import get_cifar10_loaders
from training.checkpoint import save_checkpoint, load_checkpoint
from models.fc_autoencoder import FCAutoencoder


# Configuration
EPOCHS = 20
LEARNING_RATE = 0.001
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "fc_cifar10_latest.pth"

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Device:", device)


# Load datasets
train_loader, val_loader, test_loader = get_cifar10_loaders()

print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))
print("Testing samples:", len(test_loader.dataset))


# Initialize model and optimizer
model = FCAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Resume if checkpoint exists
start_epoch = 1

if CHECKPOINT_PATH.exists():
    start_epoch, checkpoint = load_checkpoint(
        model,
        optimizer,
        CHECKPOINT_PATH,
        device
    )

    print(
        f"Resuming from epoch {start_epoch}"
    )


# Training loop
for epoch in range(start_epoch, EPOCHS + 1):

    start_time = time.time()

    model.train()

    train_running_loss = 0.0

    for images, _ in train_loader:

        images = images.to(device)

        optimizer.zero_grad()

        reconstructed = model(images)

        loss = criterion(reconstructed, images)

        loss.backward()

        optimizer.step()

        train_running_loss += loss.item() * images.size(0)

    train_loss = train_running_loss / len(train_loader.dataset)


    # Validation
    model.eval()

    val_running_loss = 0.0

    with torch.no_grad():

        for images, _ in val_loader:

            images = images.to(device)

            reconstructed = model(images)

            loss = criterion(reconstructed, images)

            val_running_loss += loss.item() * images.size(0)

    val_loss = val_running_loss / len(val_loader.dataset)


    epoch_time = time.time() - start_time

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f} "
        f"Time: {epoch_time:.2f}s"
    )


    # Save checkpoint after every completed epoch
    save_checkpoint(
        model,
        optimizer,
        epoch,
        train_loss,
        val_loss,
        CHECKPOINT_PATH
    )


print("Training completed.")
